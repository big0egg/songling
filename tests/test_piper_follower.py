"""Production P02 driver tests with real V3 serialization, no physical devices."""

import json
import struct
import sys
import time
from contextlib import ExitStack
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from lerobot.common.piper import ACTION_EE, ACTION_JOINT, ACTION_NAMES, STATE
from lerobot.configs import parser
from lerobot.datasets.piper.sampling import ActionSampling
from lerobot.inference import PiperRTCInferenceEngine, RTCInferenceConfig
from lerobot.policies import FlowDP3Config, get_policy_class, make_pre_post_processors
from lerobot.processor.piper_geometry.observation import Observation
from lerobot.robots import make_robot_from_config
from lerobot.robots.piper import (
    PiperFollower,
    PiperFollowerConfig,
    PiperObserverConfig,
    PiperSDKLimits,
)
from lerobot.robots.piper.control_bus import ControlBus
from lerobot.robots.piper.robot_kinematic_processor import (
    PiperIKError,
    PiperInverseKinematics,
)
from lerobot.robots.piper.stream import Cycle
from lerobot.rollout import RolloutConfig, build_rollout_context, create_strategy
from lerobot.rollout.configs import PiperShadowStrategyConfig, PiperStrategyConfig
from lerobot.rollout.strategies.piper import PiperStrategy, validate_execution
from lerobot.rollout.strategies.piper_metrics import METRICS
from lerobot.rollout.strategies.piper_shadow import validate_shadow
from test_piper_execution import KEYS, MemoryBus

can = pytest.importorskip("can")
pytest.importorskip("piper_sdk")


@pytest.fixture(autouse=True)
def no_hardware(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail("no hardware in follower tests")

    monkeypatch.setattr(can, "Bus", denied)
    monkeypatch.setattr(PiperFollower, "connect", denied)


def attach(robot):
    robot._resources = ExitStack()
    robot.bus = MemoryBus([0.0] * 23)
    robot.sdk_limits = PiperSDKLimits()
    now = time.monotonic_ns()
    robot.sample = Observation(
        {"status": "valid", "deadline_ns": now + 100_000_000, "planned_ns": now},
        state=np.zeros(23),
    )


def follower():
    config = PiperFollowerConfig(single_arm=True, allow_motion=True, gripper_effort=740)
    robot = make_robot_from_config(config)
    assert isinstance(robot, PiperFollower)
    attach(robot)
    return robot


def target():
    angles = [-2.12, -2.102, 1.898, 5.638, 75, 9.807]
    return dict(zip(KEYS, [*np.deg2rad(angles), 0.071], strict=True))


def test_no_dispatch_by_default_and_pairs_are_exclusive():
    cfg = SimpleNamespace(
        robot=PiperFollowerConfig(),
        strategy=PiperStrategyConfig(),
        interactive=True,
        inference=RTCInferenceConfig(),
    )
    assert type(create_strategy(cfg.strategy)) is PiperStrategy
    with pytest.raises(PermissionError):
        validate_execution(cfg)
    cfg.robot.allow_motion = True
    with pytest.raises(PermissionError):
        validate_execution(cfg)
    cfg.robot.single_arm = True
    with pytest.raises(ValueError, match="gripper_effort"):
        validate_execution(cfg)
    cfg.interactive = False
    with pytest.raises(ValueError, match="interactive"):
        validate_execution(cfg)
    cfg.robot = PiperObserverConfig()
    with pytest.raises(ValueError, match="together"):
        validate_execution(cfg)
    with pytest.raises(ValueError, match="together"):
        validate_shadow(cfg)
    cfg.strategy, cfg.robot = PiperShadowStrategyConfig(), PiperFollowerConfig()
    with pytest.raises(ValueError, match="together"):
        validate_shadow(cfg)
    with pytest.raises(ValueError, match="together"):
        validate_execution(cfg)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"speed_percent": 0},
        {"speed_percent": 101},
        {"gripper_effort": -1},
        {"gripper_effort": 5001},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        PiperFollowerConfig(**kwargs)


def test_bad_point_cloud_after_warmup_never_enables_p02(monkeypatch):
    robot = follower()
    # The valid preview frame predates the start request. Subsequent frames lack points.
    observations = iter(
        [
            Observation(
                {"depth_ns": 99}, state=np.zeros(23), vectors=np.zeros((2048, 4))
            ),
            Observation({"error": "insufficient points"}),
            Observation({"error": "insufficient points"}),
        ]
    )

    def observe():
        robot.sample = next(observations)

    wrapper = SimpleNamespace(inner=robot, get_observation=observe)
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(shutdown_event=Event()),
        hardware=SimpleNamespace(robot_wrapper=wrapper),
    )
    strategy = PiperStrategy(PiperStrategyConfig())
    strategy.preview = None
    strategy._engine = Mock(spec=PiperRTCInferenceEngine, failed=False)
    clock = Mock()
    clock.monotonic_ns.side_effect = [100, 101, 102, 2_000_000_100]
    monkeypatch.setattr("lerobot.rollout.strategies.piper.time", clock)
    with pytest.raises(RuntimeError, match="insufficient points"):
        strategy.run(ctx)
    assert not robot.bus.packets


def test_full_j7_sdk_and_no_teardown_motion():
    robot = follower()
    with pytest.raises(PermissionError):
        robot.send_action(target())
    assert not robot.bus.packets
    robot.bus.status = lambda **kw: (
        bytes.fromhex("0100010000000000"),
        bool(robot.bus.packets),
    )
    with robot.control(lambda: False):
        assert robot.bus.packets == [
            (0x471, bytes.fromhex("0702000000000000")),
            (0x151, bytes.fromhex("01010a0000000000")),
        ]
        action = target()
        sent = robot.send_action(dict(reversed(list(action.items()))))
        assert list(sent) == list(KEYS)
        assert list(sent.values()) == pytest.approx(
            robot.sdk_limits.apply(list(action.values()))
        )
        assert robot.sample.metrics["submitted_ids"] == [0x155, 0x156, 0x157, 0x159]
        packets = dict(robot.bus.packets)
        assert struct.unpack(
            ">6i", b"".join(packets[k] for k in [0x155, 0x156, 0x157])
        ) == (-2120, 0, 0, 5638, 69901, 9807)
        assert packets[0x159] == struct.pack(">iHBB", 70000, 740, 1, 0)
        with pytest.raises(RuntimeError, match="repeated"):
            robot.send_action(target())
    with pytest.raises(PermissionError):
        robot.send_action(target())
    robot.disconnect()
    assert len(robot.bus.packets) == 6


@pytest.mark.parametrize(
    "problem",
    ["expired", "nan", "missing", "cancel", "receiver", "disabled", "mode", "stale"],
)
def test_revoked_and_bad_targets_never_write(problem):
    robot = follower()
    cancelled = Event()
    with (
        pytest.raises((ValueError, PermissionError, RuntimeError, TimeoutError)),
        robot.control(cancelled.is_set),
    ):
        action = target()
        if problem == "expired":
            robot.sample.metrics["deadline_ns"] = 0
        elif problem == "nan":
            action["q3"] = float("nan")
        elif problem == "missing":
            action.pop("gripper_width")
        elif problem == "cancel":
            cancelled.set()
        elif problem == "receiver":
            robot.bus.failure = RuntimeError("disconnected")
        elif problem == "disabled":
            robot.bus.status = lambda: (bytes.fromhex("0100010000000000"), False)
        elif problem == "mode":
            robot.bus.status = lambda: (bytes(8), True)
        elif problem == "stale":
            robot.sample.metrics["status"] = "invalid"
        robot.send_action(action)
    assert [k for k, _ in robot.bus.packets] == [0x151]


def test_failed_partial_write_is_terminal_and_has_no_retry():
    robot = follower()
    send = robot.bus.send

    def fail(key, data):
        if key == 0x156:
            raise OSError("TX error")
        send(key, data)

    robot.bus.send = fail
    with pytest.raises(OSError), robot.control(lambda: False):
        robot.send_action(target())
    with pytest.raises(PermissionError), robot.control(lambda: False):
        pytest.fail("fault must be latched")
    assert [k for k, _ in robot.bus.packets] == [0x151, 0x155]
    assert (
        robot.sample.metrics["submitted_ids"] == [0x155]
        and "sent_action" not in robot.sample.metrics
    )


def frame(key, data):
    return can.Message(
        arbitration_id=key,
        is_extended_id=False,
        timestamp=time.monotonic(),
        data=bytes.fromhex(data),
    )


def test_controller_enable_reply_is_not_another_leader():
    bus = ControlBus("can0", 0)
    bus.thread = SimpleNamespace(is_alive=lambda: True)
    bus.socket = SimpleNamespace(send=lambda *args, **kwargs: None)
    bus.send(0x471, bytes.fromhex("0702000000000000"))
    ack = frame(0x476, "7100000000000000")
    bus._inspect(ack)
    with pytest.raises(RuntimeError, match="unexpected"):
        bus._inspect(ack)
    with pytest.raises(RuntimeError, match="incomplete"):
        bus.status()
    bus._inspect(frame(0x2A1, "0100010000000000"))
    for i in range(0x261, 0x267):
        bus._inspect(frame(i, "00e6001d15400000"))
    assert bus.status()[1]
    assert not bus.status(since=time.monotonic_ns())[1]
    bus._motors[0x261] = (0, True)
    with pytest.raises(RuntimeError, match="stale"):
        bus.status()


@pytest.mark.parametrize(
    "key,data",
    [
        (0x155, "0000000000000000"),
        (0x151, "0101010000000000"),
        (0x2A1, "0107010000000000"),
        (0x2A1, "0100010000000001"),
        (0x261, "00e6001d15500000"),
        (0x476, "7100000000000000"),
    ],
)
def test_reject_external_commands_and_controller_faults(key, data):
    with pytest.raises(RuntimeError):
        ControlBus("can0", 0)._inspect(frame(key, data))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize(
    "key, failure",
    [
        (ACTION_JOINT, None),
        (ACTION_EE, None),
        (ACTION_EE, "unreachable"),
        (ACTION_EE, "late"),
    ],
)
def test_formal_yaml_model_to_memory_bus(tmp_path, monkeypatch, key, failure, steps):
    """Through the public loader, RTC and unmodified send_action, using only simulated IO."""
    # draccus keeps YAML paths globally. Do not replace the next test's in-memory policy.
    monkeypatch.setattr(parser, "_config_path_args", {})
    monkeypatch.setattr(parser, "_config_yaml_overrides", {})
    from lerobot.processor.piper_geometry.calibration import Workspace, digest
    from test_piper_recording import fixture_workspace

    profile = fixture_workspace().profile
    del profile["calibration_id"]
    profile.update(
        status="demonstration",
        arm="P02",
        mapping="P01_to_P02_identity",
        tcp={"method": "nominal"},
    )
    profile["camera"]["serial"] = "offline-only"
    profile["T_E_G"][2][3] = 0.1425
    profile["calibration_id"] = digest(profile)
    workspace = tmp_path / "workspace.json"
    workspace.write_text(json.dumps(profile))
    folder = tmp_path / "best_ema"
    params = {
        "ablation": "D",
        "action_key": key,
        "n_obs_steps": steps,
        "joint_mode": "relative" if key == ACTION_JOINT and steps == 2 else "absolute",
        "d_sa_centers": [256, 128],
        "down_dims": [8, 16, 32],
        "num_inference_steps": 2,
    }
    config = FlowDP3Config(**params)
    get_policy_class("flowdp3")(config).save_pretrained(folder)
    stats = {
        k: {"mean": torch.zeros(n), "std": torch.ones(n)}
        for k, n in [(STATE, 23), ("action", config.action_dim)]
    }
    if key == ACTION_EE:
        pytest.importorskip("placo")
        # Bound the random fixture to a reachable TCP near the observed pose.
        pose = Workspace(profile).target_pose(np.deg2rad([0, 1, -1, 0, 10, 0]))
        if failure == "unreachable":
            pose[2] = 3.0
        stats["action"] = {
            "mean": torch.tensor([*pose, 0.005], dtype=torch.float32),
            "std": torch.full((10,), 1e-7),
        }
    pre, post = make_pre_post_processors(config, dataset_stats=stats)
    pre.save_pretrained(folder)
    post.save_pretrained(folder)
    sampling = ActionSampling.resolve(
        30, config.horizon, target_action_fps=10, n_obs_steps=steps
    ).metadata()
    (folder / "sampling.json").write_text(json.dumps(sampling))
    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "calibration_id": profile["calibration_id"],
                "task_id": 0,
                "task": "pick_place",
                "policy": params,
                "sampling": sampling,
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-rollout",
            "--config_path=configs/inference/piper_flowdp3_execute.yaml",
            f"--robot.output={tmp_path}",
            f"--policy.path={folder}",
            f"--robot.workspace={workspace}",
            "--robot.allow_motion=true",
            "--robot.gripper_effort=740",
            "--strategy.visualize=false",
            "--strategy.gpu_geometry=false",
            # Include the fresh history slot and a second prediction after simulated homing.
            "--duration=2.0",
        ],
    )

    @parser.wrap()
    def parse(cfg: RolloutConfig):
        return cfg

    cfg = parse()
    assert cfg.robot.home_on_start is True
    assert cfg.robot.home_joint_deg == [-0.3, 0, -0.6, -3.8, 12.6, 0]
    assert cfg.robot.home_gripper_width_mm == 5
    with pytest.raises(FileNotFoundError):
        build_rollout_context(cfg, Event())
    (folder / "evaluation.json").write_text(
        json.dumps({"step": 1, "val/action_mse": 1.0})
    )

    def connect(robot):
        attach(robot)
        robot.root.mkdir(parents=True)
        robot.workspace.target_pose = lambda q: q

        def feedback() -> list[Cycle]:
            packets = dict(robot.bus.packets)
            q = np.zeros(6)
            if 0x157 in packets:
                payload = b"".join(packets[i] for i in (0x155, 0x156, 0x157))
                q = np.deg2rad(np.asarray(struct.unpack(">6i", payload)) / 1000)
            width = int.from_bytes(packets.get(0x159, b"")[:4], "big") / 1e6
            return [Cycle(time.monotonic_ns(), False, q, width, dq=np.zeros(6))]

        robot.bus.snapshot = feedback

    def observe(robot):
        time.sleep(0.1)
        now = time.monotonic_ns()
        robot.slot = getattr(robot, "slot", now - 100_000_000) + 100_000_000
        row = dict.fromkeys(METRICS, 0.0) | {
            "planned_ns": robot.slot,
            "depth_ns": now,
            "observation_ready_ns": now,
        }
        robot.sample = Observation(
            row, state=np.zeros(23, np.float32), vectors=np.zeros((2048, 4), np.float32)
        )
        if key == ACTION_EE:
            robot.sample.state[:6] = np.deg2rad([0, 1, -1, 0, 10, 0])
        return {}

    monkeypatch.setattr(PiperFollower, "connect", connect)
    monkeypatch.setattr(PiperFollower, "get_observation", observe)
    ctx = build_rollout_context(cfg, Event())
    robot = ctx.hardware.robot_wrapper.inner
    assert ctx.data.ordered_action_keys == list(ACTION_NAMES[key])
    assert tuple(robot.action_features) == KEYS
    strategy = create_strategy(cfg.strategy)
    try:
        strategy.setup(ctx)
        assert not robot.bus.packets
        robot.prepare_interaction()
        robot.home(lambda: False)
        home = robot.bus.packets
        assert [k for k, _ in home] == [0x151, 0x155, 0x156, 0x157, 0x159]
        assert home[0][1][2] == 10
        assert struct.unpack(">6i", b"".join(data for _, data in home[1:4])) == (
            -300,
            0,
            -600,
            -3800,
            12600,
            0,
        )
        assert int.from_bytes(home[-1][1][:4], "big") == 5000
        home_count = len(home)
        if failure:
            if failure == "late":
                solve = PiperInverseKinematics._solve

                def late(*args):
                    result = solve(*args)
                    time.sleep(0.11)
                    return result

                monkeypatch.setattr(PiperInverseKinematics, "_solve", late)
            with pytest.raises(TimeoutError if failure == "late" else PiperIKError):
                strategy.run(ctx)
            assert not ctx.policy.inference.action_queue.qsize()
            assert [k for k, _ in robot.bus.packets[home_count:]] == [0x151]
        else:
            strategy.run(ctx)
        assert robot.bus.packets[home_count][1][2] == 100
        packets = len(robot.bus.packets)
    finally:
        strategy.teardown(ctx)
    assert len(robot.bus.packets) == packets
    rows = [
        json.loads(l)
        for l in (robot.root / "predictions.jsonl").read_text().splitlines()
    ]
    sent = [r for r in rows if "sent_action" in r]
    if steps == 2:
        assert [r["status"] for r in rows[:2]] == ["waiting", "waiting"]
        assert not any("sent_action" in r for r in rows[:2])
        if sent:
            assert sent[0]["chunk_planned_ns"] == rows[1]["planned_ns"]
    if failure:
        assert not sent and rows[-1]["dispatch_error"]
        assert rows[-1]["status"] == ("expired" if failure == "late" else "ik_failed")
        return
    assert (
        len(sent) >= 8
        and 4 * len(sent) + 1 + home_count == packets
        and rows[0]["status"] == "waiting"
    )
    assert len({r["chunk_planned_ns"] for r in sent}) >= 2
    for r in sent:
        assert len(r["candidate"]) == config.action_dim
        if key == ACTION_EE:
            assert len(r["actions"]) == 16 and len(r["actions"][0]) == 10
            assert len(r["candidate_j7"]) == 7 and len(r["feedback_action"]) == 7
            assert np.isfinite(r["ik_mm"]) and r["ik_mm"] >= 0
            assert 0 <= r["ik_deg"] <= 180
            assert r["ik_ready_ns"] <= r["send_ns"] < r["deadline_ns"]
        assert r["dispatch_allowed"] and r["response_ns"] > r["sent_ns"]
        assert list(r["sent_action"].values()) == pytest.approx(r["limited_action"])
        assert r["submitted_ids"] == [0x155, 0x156, 0x157, 0x159]
