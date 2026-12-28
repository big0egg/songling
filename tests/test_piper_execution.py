"""Finite P02 integration test. The default uses archived depth and memory-only CAN.

The random policy lives in RAM. Only this file knows about the recorded commands.
Pytest never runs the hardware CLI.
"""

import argparse
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from unittest.mock import patch

import draccus
import numpy as np
import pytest
import torch
import yaml
from lerobot.common.piper import ACTION_JOINT, ACTION_NAMES, STATE, STATE_NAMES
from lerobot.datasets.piper.replay import review
from lerobot.datasets.piper.synchronizer import PERIOD
from lerobot.inference import InferenceEngineConfig, create_inference_engine
from lerobot.policies import FlowDP3Config, get_policy_class, make_pre_post_processors
from lerobot.processor import make_default_processors
from lerobot.processor.piper_geometry.calibration import Workspace, digest
from lerobot.processor.piper_geometry.observation import Observation
from lerobot.robots.piper import (
    PiperFollower,
    PiperFollowerConfig,
    PiperObserver,
    PiperObserverConfig,
    PiperSDKLimits,
)
from lerobot.robots.piper.stream import Cycle
from lerobot.rollout import (
    DatasetContext,
    HardwareContext,
    PolicyContext,
    ProcessorContext,
    RolloutConfig,
    RolloutContext,
    RuntimeContext,
)
from lerobot.rollout.configs import PiperShadowStrategyConfig, PiperStrategyConfig
from lerobot.rollout.robot_wrapper import ThreadSafeRobot
from lerobot.rollout.strategies.piper import PiperStrategy
from lerobot.rollout.strategies.piper_metrics import METRICS
from lerobot.rollout.strategies.piper_shadow import (
    PiperShadowStrategy,
    prepare_acceleration,
)
from PIL import Image

EPISODE = Path("data/runs/task_000_pick_place/episode_000001")
KEYS = ACTION_NAMES[ACTION_JOINT]


def selected(rows, start, count):
    part = rows[start : start + count]
    if start < 0 or count <= 0 or len(part) != count:
        raise ValueError("missing requested frames")
    result = []
    for i, row in enumerate(part, start):
        if (
            row["frame_index"] != i
            or not row["trainable"]
            or not row["action_valid"]
            or row["action_source"] != "observed"
            or row["target_q"] is None
            or row["target_width_m"] is None
            or row["planned_ns"] != part[0]["planned_ns"] + (i - start) * PERIOD
        ):
            raise ValueError(f"missing or invalid recorded target {i}")
        values = (*row["target_q"], row["target_width_m"])
        if len(values) != 7 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"nonfinite or incomplete recorded target {i}")
        result.append((i, dict(zip(KEYS, values, strict=True))))
    return result


class MemoryBus:
    """No CAN socket. Feedback represents an archived pose, not an actuator simulation."""

    failure = None

    def __init__(self, state):
        self.state = state
        self.packets = []
        self.counters = {"tx_delta": 0}

    def check_link(self):
        pass

    def status(self, *, since=0):
        return bytes.fromhex("0100010000000000"), True

    def review_status(self):
        return *self.status(), 0, 0

    def snapshot(self):
        return [
            Cycle(time.monotonic_ns(), False, np.array(self.state[:6]), self.state[21])
        ]

    def send(self, key, data):
        self.packets.append((key, data))
        self.counters["memory_packets"] = len(self.packets)


class FixtureFollower(PiperFollower):
    """No fallback. Only finite commands from the prevalidated sequence can reach the driver."""

    log_prefix = "fixture"

    def __init__(self, config, targets, gripper_only=False, start_deg=None):
        super().__init__(config)
        self.targets = targets
        self.gripper_only = gripper_only
        self.start_deg = (
            None if start_deg is None else np.asarray(start_deg, dtype=float)
        )
        self.return_action = None
        self.used = 0

    def check_start(self):
        latest = self.bus.snapshot()[-1]
        if latest.reason or self.used or not self.targets:
            raise RuntimeError("missing feedback or spent test sequence")
        if self.gripper_only:
            if abs(latest.width - self.targets[0][1]["gripper_width"]) > 0.001:
                raise RuntimeError("gripper must already be near the first width")
        else:
            start = [self.targets[0][1][k] for k in KEYS[:6]]
            if self.start_deg is None:
                expected = np.rad2deg(start)
                tolerance = 1.0
            else:
                expected = self.start_deg
                tolerance = 0.5
                if (
                    expected.shape != (6,)
                    or not np.isfinite(expected).all()
                    or np.max(np.abs(expected - np.rad2deg(start))) > 6
                ):
                    raise ValueError(
                        "expected an approved start within 6 degrees of frame 12"
                    )
            current = np.rad2deg(latest.q)
            delta = np.abs(current - expected)
            if self.start_deg is not None:
                # On enable a joint just outside its limit may settle at the boundary.
                boundary = np.rad2deg(
                    self.sdk_limits.apply([*np.deg2rad(expected), latest.width])[:6]
                )
                delta = np.maximum(
                    np.minimum(expected, boundary) - current,
                    current - np.maximum(expected, boundary),
                )
            if not np.isfinite(delta).all() or delta.max() > tolerance:
                raise RuntimeError(
                    f"initial joint mismatch in degrees {delta}. No automatic approach."
                )
            if self.return_action is None:
                origin = latest.q if self.start_deg is None else np.deg2rad(expected)
                clipped = self.sdk_limits.apply([*origin, latest.width])
                self.return_action = dict(zip(KEYS, clipped, strict=True))
                record = {
                    "initial_deg": current.tolist(),
                    "return_deg": np.rad2deg(clipped[:6]).tolist(),
                }
                (self.root / "initial.json").write_text(json.dumps(record, indent=2))
                print(record, flush=True)

    def configure(self):
        self.check_start()
        if self.gripper_only:
            self._check()
            self.bus.check_link()
            status, enabled = self.bus.status()
            if not enabled or status[0] != 1 or status[2] != 1:
                raise RuntimeError(
                    "gripper test requires an already enabled arm in CAN MOVE J"
                )
        else:
            super().configure()
        self.check_start()

    def send_action(self, action):
        if self.used >= len(self.targets):
            raise RuntimeError("test targets exhausted")
        if not self.used:
            self.check_start()
        frame, recorded = self.targets[self.used]
        row = self.sample.metrics
        if [action[key] for key in KEYS] != row["candidate"]:
            raise RuntimeError("dispatch action differs from the selected RTC slot")
        row.update(source_frame=frame, recorded_target=recorded)
        self.used += 1
        if self.gripper_only:
            return self._submit(None, round(recorded["gripper_width"] * 1e6))
        return super().send_action(recorded)


class ArchiveFollower(FixtureFollower):
    """Never call the physical connect path. Replay inputs in camera slots."""

    log_prefix = "simulation"

    def connect(self, calibrate=False):
        self.root.mkdir(parents=True, exist_ok=False)
        self._resources = ExitStack()
        self.sdk_limits = PiperSDKLimits()
        self.bus = MemoryBus(list(self.rows[12]["state"]))
        if self.start_deg is not None:
            self.bus.state[:6] = np.deg2rad(self.start_deg).tolist()
        self.number = 0
        self.slot = None

    def get_observation(self):
        index = self.number
        self.number += 1
        row = self.rows[index]
        state = np.asarray(row["state"], dtype=np.float32)
        with Image.open(EPISODE / "depth" / f"{index:06d}.png") as image:
            depth = np.array(image)
        stamp = time.monotonic_ns()
        self.slot = (
            stamp
            if self.slot is None or self.used == len(self.targets)
            else self.slot + PERIOD
        )
        time.sleep(max(0, self.slot - stamp) / 1e9)
        t = time.monotonic_ns()
        metrics = dict.fromkeys(METRICS, 0.0) | {
            "planned_ns": self.slot,
            "depth_ns": self.slot,
            "archive_index": index,
        }
        xyz, vec = (self.gpu_geometry or self.workspace.geometry)(
            depth, state[12:15], metrics
        )
        metrics["observation_ready_ns"] = time.monotonic_ns()
        metrics["geometry_ms"] = (metrics["observation_ready_ns"] - t) / 1e6
        self.sample = Observation(metrics, state=state, xyz=xyz, vectors=vec)
        return dict(zip(STATE_NAMES, state.tolist(), strict=True))


def stable_feedback(robot, target, label):
    """Verify fresh P02 position feedback before and after the single return command."""
    goal = np.rad2deg([target[k] for k in KEYS[:6]])
    archived = isinstance(robot, ArchiveFollower)
    if archived:
        robot.bus.state = [*np.deg2rad(goal), *([0.0] * 17)]
    deadline = time.monotonic() + 5
    good_since = None
    with (robot.root / "settling.jsonl").open("a", buffering=1) as stream:
        while time.monotonic() < deadline:
            robot._check()
            status, enabled = robot.bus.status()
            samples = robot.bus.snapshot()
            actual = samples[-1]
            if actual.reason or not enabled or status[0] != 1 or status[2] != 1:
                raise RuntimeError("lost P02 control or feedback during settling")
            q = np.rad2deg(actual.q)
            event = {
                "stage": label,
                "ns": actual.ns,
                "status": status.hex(),
                "actual_deg": q.tolist(),
                "target_deg": goal.tolist(),
                "max_error_deg": float(np.max(np.abs(q - goal))),
            }
            stream.write(json.dumps(event) + "\n")
            if (
                status[4] == 0  # Controller reports that the target has been reached.
                and event["max_error_deg"] <= 1
            ):
                if good_since is None:
                    good_since = actual.ns
                # The archive bus only has one synthetic pose. Live feedback must
                # meet the same speed and joint-span checks as a normal return.
                if actual.ns - good_since >= 200_000_000 and (
                    archived
                    or PiperFollower.stationary_window(samples, good_since)[0]
                    is not None
                ):
                    print(event, flush=True)
                    return
            else:
                good_since = None
            time.sleep(0.01)
    raise TimeoutError(f"P02 did not settle at {label}: {event}")


def return_after_test(robot):
    target = robot.return_action
    stable_feedback(robot, robot.targets[-1][1], "recorded")
    robot.bus.check_link()
    # Use a fresh observation and a separate logged command. Do not consume another RTC target.
    end = time.monotonic() + 2
    while time.monotonic() < end:
        robot.get_observation()
        row = robot.sample.metrics
        if (
            robot.sample.state is not None
            and time.monotonic_ns() < row["depth_ns"] + PERIOD
        ):
            break
    else:
        raise TimeoutError("no fresh observation for return")
    row.update(status="valid", deadline_ns=row["depth_ns"] + PERIOD)
    if robot.config.gripper_effort is not None:
        raise RuntimeError("joint-only return must omit gripper")
    PiperFollower.send_action(robot, target)
    (robot.root / "return.json").write_text(json.dumps(row, indent=2))
    stable_feedback(robot, target, "returned")


class FiniteRun(PiperStrategy):
    def _dispatch(self, ctx, row):
        super()._dispatch(ctx, row)
        robot = ctx.hardware.robot_wrapper.inner
        if robot.used == len(robot.targets):
            if not robot.gripper_only:
                return_after_test(robot)
            ctx.runtime.shutdown_event.set()


class PreviewRun(PiperShadowStrategy):
    """Physically read-only observer. No follower or control transport is created."""

    def _dispatch(self, ctx, row):
        robot = ctx.hardware.robot_wrapper.inner
        frame, target = robot.targets[robot.used]
        row.update(source_frame=frame, recorded_target=target)
        robot.used += 1
        if robot.used == len(robot.targets):
            ctx.runtime.shutdown_event.set()


def make_context(robot, rows, ws, observe):
    # No disk checkpoint, no change to the production model loader.
    torch.manual_seed(42)
    params = yaml.safe_load(Path("configs/train/pick_place.yaml").read_text())
    params.pop("sampling", None)
    model_cfg = FlowDP3Config(device="cuda", **params)
    policy = get_policy_class("flowdp3")(model_cfg).eval().cuda()
    good = [r for r in rows if r["trainable"]]
    stats = {}
    for key, vals in (
        (STATE, [r["state"] for r in good]),
        ("action", [[*r["target_q"], r["target_width_m"]] for r in good]),
    ):
        v = torch.tensor(vals, dtype=torch.float32)
        stats[key] = {"mean": v.mean(0), "std": v.std(0, correction=0).clamp_min(1e-6)}
    pre, post = make_pre_post_processors(model_cfg, dataset_stats=stats)
    raw = yaml.safe_load(
        Path("configs/inference/piper_flowdp3_execute.yaml").read_text()
    )
    rtc = draccus.decode(InferenceEngineConfig, raw["inference"])
    model_cfg.rtc_config = rtc.rtc
    policy.init_rtc_processor()
    model_cfg.pretrained_path = "in-memory-random-fixture"
    strategy_cls = PiperShadowStrategyConfig if observe else PiperStrategyConfig
    strategy = strategy_cls(use_cudnn=False, gpu_geometry=True, visualize=False)
    cfg = RolloutConfig(
        robot=robot.config,
        policy=model_cfg,
        strategy=strategy,
        inference=rtc,
        device="cuda",
        fps=10,
        duration=10,
        tf32=False,
        return_to_initial_position=False,
    )
    wrapper = ThreadSafeRobot(robot)
    features = {STATE: {"dtype": "float32", "shape": (23,), "names": list(STATE_NAMES)}}
    stop = Event()
    engine = create_inference_engine(
        rtc,
        policy=policy,
        preprocessor=pre,
        postprocessor=post,
        robot_wrapper=wrapper,
        dataset_features=features,
        ordered_action_keys=list(KEYS),
        task="pick_place",
        fps=10,
        device="cuda",
        shutdown_event=stop,
    )
    robot.workspace, robot.tolerance_ms = ws, 10
    prepare_acceleration(robot, policy, strategy)
    return RolloutContext(
        RuntimeContext(cfg, stop),
        HardwareContext(wrapper, None),
        PolicyContext(policy, pre, post, engine),
        ProcessorContext(*make_default_processors()),
        DatasetContext(None, dataset_features=features, ordered_action_keys=list(KEYS)),
    )


def fixture_inputs(empty_table=False):
    """Verify the archived task and workspace before creating any hardware transport."""
    meta, ws, rows = review(EPISODE)
    ws.require_real()
    if (
        meta["outcome"] != "success"
        or meta["episode_id"] != EPISODE.name
        or meta["task_id"] != 0
        or meta["calibration_id"]
        != json.loads(Path("data/runs/v03/workspace.json").read_text())[
            "calibration_id"
        ]
    ):
        raise ValueError("episode or workspace mismatch")
    if empty_table:
        # Test-only geometry copy. Never update the recording or the training workspace.
        profile = {k: v for k, v in ws.profile.items() if k != "calibration_id"}
        profile["crop"] = profile["crop"] | {"voxel_size": 0.007}
        profile["calibration_id"] = digest(profile)
        ws = Workspace(profile)
    return meta, ws, rows


def run(
    *,
    count=1,
    observe=False,
    live=False,
    gripper=False,
    effort=None,
    start_deg=None,
    empty_table=False,
    output=Path("data/inference"),
):
    if observe and live or count not in (1, 3, 8):
        raise ValueError("invalid finite test")
    if gripper and live and effort is None:
        raise ValueError("explicit SDK gripper effort required")
    if not gripper and effort is not None:
        raise ValueError("joint-only checks must not control the gripper")
    if not torch.cuda.is_available():
        raise RuntimeError("use lerobot-cuda on the CUDA host")
    meta, ws, rows = fixture_inputs(empty_table)
    targets = selected(rows, 60 if gripper else 12, 6 if gripper else count)
    if observe:
        robot = PiperObserver(PiperObserverConfig(single_arm=True, output=output))
        robot.targets, robot.used = targets, 0
    else:
        cls = FixtureFollower if live else ArchiveFollower
        config = PiperFollowerConfig(
            single_arm=True,
            allow_motion=True,
            output=output,
            gripper_effort=(effort if live else 1000) if gripper else None,
        )
        robot = cls(config, targets, gripper, start_deg)
        robot.rows = rows
    ctx = make_context(robot, rows, ws, observe)
    strategy = (PreviewRun if observe else FiniteRun)(ctx.runtime.cfg.strategy)
    # The first frameset may fail before strategy.setup initializes either handle.
    strategy.log = strategy.preview = None
    print("Test frames", [i for i, _ in targets], "logs", robot.root, flush=True)
    robot.connect()
    try:
        (robot.root / "fixture.json").write_text(
            json.dumps(
                {
                    "voxel_size": ws.geometry.voxel_size,
                    "source_calibration_id": meta["calibration_id"],
                    "live": live,
                    "observe": observe,
                    "frames": [i for i, _ in targets],
                },
                indent=2,
            )
        )
        ctx.hardware.robot_wrapper.get_observation()
        strategy.setup(ctx)
        if live:
            robot.check_start()
            phrase = "P02 GRIPPER" if gripper else f"P02 JOINTS {count}"
            print(
                "P02 feedback (deg)", np.rad2deg(robot.bus.snapshot()[-1].q), flush=True
            )
            print("Controller status and enable", robot.bus.status(), flush=True)
            print(
                "Input quality",
                robot.sample.metrics.get("voxel_points"),
                robot.sample.metrics.get("error"),
                flush=True,
            )
            if (
                input(
                    f"Confirm isolated, unloaded P02, clear workspace and emergency stop ready. Type {phrase}: "
                )
                != phrase
            ):
                raise PermissionError("motion not confirmed")
        strategy.run(ctx)
    finally:
        strategy.teardown(ctx)
    if robot.used != len(targets):
        raise RuntimeError("incomplete test")
    log = [
        json.loads(line)
        for line in (robot.root / "predictions.jsonl").read_text().splitlines()
    ]
    dispatched = [r for r in log if "source_frame" in r]
    if [r["source_frame"] for r in dispatched] != [i for i, _ in targets]:
        raise RuntimeError("source frame mismatch")
    if not observe:
        for r, (_, recorded) in zip(dispatched, targets, strict=True):
            keys = KEYS[6:] if gripper else KEYS[:6]
            if set(r["sent_action"]) != set(keys) or any(
                abs(r["sent_action"][k] - recorded[k]) > 1e-7 for k in keys
            ):
                raise RuntimeError("different serialized command")
    print("Results", robot.root, robot.bus.counters)
    return robot.root


@pytest.mark.parametrize(
    "change",
    [
        {"action_valid": False},
        {"action_source": "held"},
        {"frame_index": 17},
        {"planned_ns": 2 * PERIOD},
        {"target_q": [math.nan] * 6},
        {"target_width_m": None},
    ],
)
def test_never_skip_or_fill_an_invalid_target(change):
    row = {
        "trainable": True,
        "target_q": [0.0] * 6,
        "target_width_m": 0.0,
        "frame_index": 0,
        "action_valid": True,
        "action_source": "observed",
        "planned_ns": 0,
    }
    with pytest.raises(ValueError):
        selected([row, row | {"frame_index": 1, "planned_ns": PERIOD} | change], 0, 2)


def test_no_fallback_to_model_on_exhaustion_or_initial_mismatch(tmp_path):
    cfg = PiperFollowerConfig(single_arm=True, allow_motion=True, output=tmp_path)
    recorded = dict.fromkeys(KEYS, 0.0)
    robot = FixtureFollower(cfg, [(12, recorded)])
    robot.root.mkdir()
    robot.bus = MemoryBus([0.0] * 23)
    robot.bus.state[3] = 0.35
    with pytest.raises(RuntimeError, match="initial joint mismatch"):
        robot.check_start()
    robot.used = 1
    with pytest.raises(RuntimeError, match="exhausted"):
        robot.send_action(dict.fromkeys(KEYS, 1.0))
    assert not robot.bus.packets


def test_near_target_but_controller_still_moving(tmp_path):
    robot = FixtureFollower(PiperFollowerConfig(output=tmp_path), [])
    robot.root.mkdir()
    robot.bus = MemoryBus([0.0] * 23)
    robot.bus.status = lambda: (bytes.fromhex("0100010001000000"), True)
    stamps = iter([0, 300_000_000])
    robot.bus.snapshot = lambda: [Cycle(next(stamps), False, np.zeros(6), 0.0)]
    with (
        patch.object(robot, "_check"),
        patch(f"{__name__}.time") as clock,
        pytest.raises(TimeoutError, match="did not settle"),
    ):
        clock.monotonic.side_effect = [0, 0, 0.3, 6]
        stable_feedback(robot, dict.fromkeys(KEYS, 0.0), "returned")
    assert not robot.bus.packets


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not EPISODE.is_dir(),
    reason="requires CUDA and local archive",
)
@pytest.mark.parametrize(
    "count,gripper", [(1, False), (3, False), (8, False), (1, True)]
)
def test_full_archived_injection(tmp_path, count, gripper):
    with (
        patch("can.Bus", side_effect=AssertionError("unexpected hardware")),
        patch.object(
            PiperObserver,
            "connect",
            side_effect=AssertionError("unexpected live device"),
        ),
    ):
        root = run(count=count, gripper=gripper, output=tmp_path)
    summary = json.loads((root / "summary.json").read_text())
    assert summary["link"]["tx_delta"] == 0
    assert summary["link"]["memory_packets"] == (6 if gripper else 1 + 3 * (count + 1))
    assert summary["submitted_targets"] == (6 if gripper else count)
    assert summary["dispatch_errors"] == 0
    rows = [
        json.loads(line)
        for line in (root / "predictions.jsonl").read_text().splitlines()
    ]
    dispatched = [r for r in rows if "sent_action" in r]
    assert [r["source_frame"] for r in dispatched] == (
        list(range(60, 66)) if gripper else list(range(12, 12 + count))
    )
    assert all(
        r["submitted_ids"] == ([0x159] if gripper else [0x155, 0x156, 0x157])
        for r in dispatched
    )
    assert all(
        r["candidate"] != list(r["recorded_target"].values()) for r in dispatched
    )
    assert (root / "return.json").is_file() != gripper


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flag = parser.add_mutually_exclusive_group()
    flag.add_argument(
        "--observe", action="store_true", help="read-only live RGB-D and P02"
    )
    flag.add_argument(
        "--live",
        action="store_true",
        help="physical motion, requires on-site confirmation",
    )
    parser.add_argument("--count", choices=(1, 3, 8), type=int, default=1)
    parser.add_argument(
        "--gripper",
        action="store_true",
        help="only frames 60-65 gripper widths, no arm targets",
    )
    parser.add_argument(
        "--empty-table",
        action="store_true",
        help="7 mm test-only voxel size, keep 2048 distinct points",
    )
    parser.add_argument(
        "--start-deg",
        type=float,
        nargs=6,
        help="verified initial joint angles for this test, in degrees",
    )
    parser.add_argument("--effort", type=int, help="gripper effort in 0.001 N m")
    run(**vars(parser.parse_args()))
