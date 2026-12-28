"""Single-target PiPER commissioning probe. Run from the project root.

Default: archived RGB-D, CUDA and simulated CAN. --observe: live receive-only.
--check-start: isolated P02, live CAN feedback only. Exit after checking frame 12.
--live: separate on-site confirmation, one prevalidated frame 12 joint target,
automatic P request on motion, no automatic return. Model outputs are never sent.
In the focused window use Space for start/end, P for pause/resume, R for
approved manual return, S/F for results and Q to quit. Resume is prediction only
once the joint target has been used. The six-axis command is logged in probe.json,
never represented as a complete J7 action in the four-stream episode.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import struct
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from lerobot.datasets.piper.synchronizer import PERIOD
from lerobot.processor.piper_geometry.observation import Observation
from lerobot.robots.piper import (
    PiperFollower,
    PiperFollowerConfig,
    PiperObserver,
    PiperSDKLimits,
)
from lerobot.robots.piper.stream import Cycle
from lerobot.rollout import InteractiveSession, LinkedEvent
from lerobot.rollout.strategies.piper import PiperStrategy
from lerobot.rollout.strategies.piper_metrics import METRICS
from lerobot.rollout.strategies.piper_shadow import PiperShadowStrategy
from test_piper_execution import (
    EPISODE,
    KEYS,
    FixtureFollower,
    MemoryBus,
    fixture_inputs,
    make_context,
    selected,
)

# These are dummy feedback and opening for the simulator only.
_SIM_START = [-2.12, 0.0, 0.0, 8.1, 15.239, 9.807]
_FRAME_12_MDEG = (-2120, 0, 0, 5638, 15239, 9807)
_START_LIMIT_DEG = 6.0


def check_live_start(output: Path = Path("data/inference/probes/start")) -> dict:
    """Measure the current start envelope. No follower, enable, home or policy."""
    import can
    import pyarrow.parquet as pq
    from lerobot.cameras.realsense.rgbd_stream import HostClock
    from lerobot.scripts.piper_record import PassiveLog

    rows = (
        pq.read_table(
            EPISODE / "frames.parquet",
            columns=[
                "frame_index",
                "trainable",
                "action_valid",
                "action_source",
                "target_q",
                "target_width_m",
                "planned_ns",
            ],
        )
        .slice(0, 13)
        .to_pylist()
    )
    _, action = selected(rows, 12, 1)[0]
    target = np.rad2deg([action[name] for name in KEYS[:6]])
    if tuple(np.rint(target * 1000)) != _FRAME_12_MDEG:
        raise ValueError("recording differs from the reviewed frame 12")
    root = output / str(time.time_ns())
    root.mkdir(parents=True, exist_ok=False)
    clock = HostClock.now()
    with PassiveLog(root, "can0", clock.offset, single_arm=True) as receiver:
        time.sleep(3.0)
        samples = receiver.snapshot()
        age_ms = (time.monotonic_ns() - samples[-1].ns) / 1e6

    if any(s.reason or s.q is None or s.dq is None for s in samples):
        raise RuntimeError("incomplete P02 feedback")
    q = np.rad2deg([s.q for s in samples])
    dq = np.asarray([s.dq for s in samples])
    if not np.isfinite(q).all() or not np.isfinite(dq).all():
        raise RuntimeError("invalid P02 feedback")
    status = []
    drives = {}
    with gzip.open(root / "can.log.gz", "rt", encoding="ascii") as stream:
        for msg in can.CanutilsLogReader(stream):
            key = msg.arbitration_id
            stamp = round(msg.timestamp * 1e6) * 1000 + clock.offset
            if 0x150 <= key <= 0x17F or key in (0x470, 0x471):
                raise RuntimeError("external control traffic on P02")
            if stamp < samples[0].ns:
                continue
            if key == 0x2A1:
                status.append((stamp, bytes(msg.data)))
            elif 0x261 <= key <= 0x266:
                drives[key] = (stamp, msg.data[5])
    if not status or len(drives) != 6 or any(len(data) != 8 for _, data in status):
        raise RuntimeError("missing controller or motor status")
    oldest = min(status[-1][0], *(stamp for stamp, _ in drives.values()))
    if samples[-1].ns - oldest >= 100_000_000 or not -1 <= age_ms < 100:
        raise RuntimeError("stale P02 feedback")

    delta = target - q[-1]
    span = np.ptp(q, axis=0)
    speed = float(np.max(np.abs(dq)))
    reasons = []
    if (
        samples[-1].ns - samples[0].ns < 200_000_000
        or max(np.diff([s.ns for s in samples]), default=0) > 50_000_000
        or speed > PiperFollower.STILL_SPEED_RAD_S
        or PiperFollower.exceeds_still_span(float(np.max(span)))
    ):
        reasons.append("standstill not confirmed")
    if any(d[0] not in (0, 1) or d[1] or d[3] or d[4] or any(d[6:]) for _, d in status):
        reasons.append("controller state or previous arrival unconfirmed")
    if any(bits & ~0x40 for _, bits in drives.values()):
        reasons.append("motor fault")
    for axis, error in enumerate(delta, 1):
        if abs(error) > _START_LIMIT_DEG:
            reasons.append(
                f"J{axis} differs by {abs(error):.3f} deg (limit {_START_LIMIT_DEG:g})"
            )
    report = {
        "stage": "live_start_check_only",
        "directory": str(root),
        "action_authorized": False,
        "feedback_samples": len(samples),
        "current_deg": q[-1].round(3).tolist(),
        "frame_12_deg": target.round(3).tolist(),
        "delta_deg": delta.round(3).tolist(),
        "span_deg": span.round(3).tolist(),
        "max_abs_speed_rad_s": speed,
        "controller_status": status[-1][1].hex(),
        "enabled": [bool(drives[k][1] & 0x40) for k in sorted(drives)],
        "raw_width_mm": round(samples[-1].raw_width * 1000, 3),
        "blockers": reasons,
        "link": receiver.counters,
    }
    (root / "start_check.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    return report


class SimBus(MemoryBus):
    """Time-varying position feedback for testing cancellation, not a model of the real brakes."""

    def __init__(self):
        super().__init__([0.0] * 23)
        self.q = np.deg2rad(_SIM_START)
        self.goal = self.q.copy()
        self.width = 0.0
        self.start = 0
        self.parts = {}

    def snapshot(self):
        now = time.monotonic_ns()
        fraction = min(1.0, (now - self.start) / 600_000_000)
        dq = (self.goal - self.q) / 0.6 if fraction < 1 else np.zeros(6)
        return [
            Cycle(
                now, False, self.q + (self.goal - self.q) * fraction, self.width, dq=dq
            )
        ]

    def status(self, *, since=0):
        moving = bool(np.any(self.snapshot()[-1].dq))
        return bytes([1, 0, 1, 0, int(moving), 0, 0, 0]), True

    def send(self, key, data):
        super().send(key, data)
        if key in (0x155, 0x156, 0x157):
            self.parts[key] = data
            if key == 0x157:
                raw = b"".join(self.parts[k] for k in (0x155, 0x156, 0x157))
                self.q = self.snapshot()[-1].q
                self.goal = np.deg2rad(np.asarray(struct.unpack(">6i", raw)) / 1000)
                self.start = time.monotonic_ns()
                self.parts.clear()
        elif key == 0x150:
            self.q = self.snapshot()[-1].q
            self.goal = self.q.copy()
        elif key == 0x159:
            self.width = int.from_bytes(data[:4], "big") / 1e6


class ProbeFollower(FixtureFollower):
    """One recorded arm command for the entire process, including across resume and new trials."""

    log_prefix = "probe"

    def __init__(self, cfg, rows, start, mode):
        super().__init__(cfg, selected(rows, 12, 1), start_deg=start)
        self.mode = mode
        self.confirmed = False
        self.target_deg = np.rad2deg([self.targets[0][1][k] for k in KEYS[:6]])
        if tuple(round(v * 1000) for v in self.target_deg) != _FRAME_12_MDEG:
            raise ValueError("frame 12 does not match the reviewed six-axis command")
        self.report = {
            "mode": mode,
            "source_frame": 12,
            "target_deg": self.target_deg.tolist(),
            "evidence": "no_command",
            "test_only": True,
        }
        self.samples = []
        self.home_done = False

    def _open_bus(self, offset):
        if self.mode == "observe":
            return PiperObserver._open_bus(self, offset)
        if self.mode != "live":
            raise PermissionError("offline probe cannot open CAN")
        return super()._open_bus(offset)

    def check_start(self):
        super().check_start()
        actual = self.bus.snapshot()[-1]
        q = np.rad2deg(actual.q)
        if (
            actual.reason
            or not math.isfinite(actual.width)
            or actual.dq is None
            or not np.isfinite(actual.dq).all()
            or np.max(np.abs(actual.dq)) > self.STILL_SPEED_RAD_S
        ):
            raise RuntimeError("stationary six-axis feedback required")
        if (
            not np.isfinite(q).all()
            or np.max(np.abs(q - self.target_deg)) > _START_LIMIT_DEG
        ):
            raise RuntimeError("frame 12 exceeds the approved start envelope")
        if self.mode == "live" and self.config.home_joint_deg is not None:
            expected = np.rad2deg([self.return_action[k] for k in KEYS[:6]])
            if not np.allclose(
                self.config.home_joint_deg, expected, atol=0.00051, rtol=0
            ):
                raise ValueError(
                    "return must equal the explicitly accepted SDK-limited start"
                )
            if abs(actual.width * 1000 - self.config.home_gripper_width_mm) > 1:
                raise ValueError("home opening must match the initial feedback")

    def configure(self):
        if self.mode == "observe":
            raise PermissionError("passive probe")
        if self.mode == "live" and not self.confirmed:
            raise PermissionError("onsite confirmation missing")
        if self._homing:
            return PiperFollower.configure(self)
        super().configure()

    def send_action(self, action):
        if self.mode == "observe" or self.used or self._homing:
            raise PermissionError("no eligible probe target")
        if [action[k] for k in KEYS] != self.sample.metrics["candidate"]:
            raise RuntimeError("unexpected RTC selection")
        self.check_start()
        self.used = 1
        self.report["start_deg"] = np.rad2deg(self.bus.snapshot()[-1].q).tolist()
        # Do not forward action, even when the sequence is exhausted. No gripper on this path.
        self.report["evidence"] = "unconfirmed"
        applied = self._submit(_FRAME_12_MDEG, None)
        self.report.update(sent_ns=self.sample.metrics["sent_ns"], sent_action=applied)
        return applied

    def home(self, cancelled):
        if (
            self.mode == "observe"
            or "sent_ns" not in self.report
            or self.home_done
            or self.config.home_joint_deg is None
        ):
            raise PermissionError("no approved manual return")
        feedback = self.bus.snapshot()[-1]
        delta = np.rad2deg(feedback.q) - self.config.home_joint_deg
        if feedback.reason or not np.isfinite(delta).all() or np.max(np.abs(delta)) > 6:
            raise RuntimeError("outside approved return envelope")
        super().home(cancelled)
        self.home_done = True

    def request_pause(self):
        before = time.monotonic_ns()
        super().request_pause()
        if self._pause_ns and "pause_ns" not in self.report:
            self.report.update(pause_ns=before, stop_submitted_ns=time.monotonic_ns())

    def measure(self):
        feedback = self.bus.snapshot()[-1]
        if feedback.reason or not np.isfinite(feedback.q).all():
            raise RuntimeError("incomplete probe feedback")
        status, _ = self.bus.status()
        q = np.rad2deg(feedback.q)
        if not self.samples or feedback.ns > self.samples[-1]["ns"]:
            self.samples.append(
                {"ns": feedback.ns, "deg": q.tolist(), "not_at_target": status[4] == 1}
            )
        start = self.report["start_deg"]
        delta = self.target_deg - start
        axis = int(np.argmax(np.abs(delta)))
        return status[4] == 1 and (q[axis] - start[axis]) * np.sign(delta[axis]) >= 0.2

    def confirm_pause(self, on_wait=None):
        if (
            not self._pause_ns
            or "confirmed_ns" in self.report
            or "sent_ns" not in self.report
        ):
            return super().confirm_pause(on_wait)

        def collect():
            self.measure()
            if on_wait:
                on_wait()

        super().confirm_pause(collect)
        self.report["confirmed_ns"] = time.monotonic_ns()
        self.report.update(pause_evidence(self.samples, self.report))


def pause_evidence(samples, report):
    """Finishing the original move is not evidence that a pause interrupted it."""
    before = [s for s in samples if report["sent_ns"] <= s["ns"] <= report["pause_ns"]]
    after = [s for s in samples if s["ns"] >= report["stop_submitted_ns"]]
    if not before or not after or report["pause_ns"] - before[-1]["ns"] > 50_000_000:
        return {"evidence": "insufficient_feedback"}
    last = before[-1]
    q0 = np.asarray(last["deg"])
    q = np.asarray([s["deg"] for s in after])
    goal = np.asarray(report["target_deg"])
    axis = int(np.argmax(np.abs(goal - report["start_deg"])))
    remaining = float(abs(q[-1, axis] - goal[axis]))
    start = report["start_deg"][axis]
    direction = np.sign(goal[axis] - start)
    interrupted = (
        last["not_at_target"]
        and (q0[axis] - start) * direction >= 0.2
        and (goal[axis] - q0[axis]) * direction > 1
        and np.all((goal[axis] - q[:, axis]) * direction > 1)
    )
    return {
        "evidence": "stopped_short_of_goal" if interrupted else "inconclusive",
        "measured_joint": axis + 1,
        "remaining_deg": remaining,
        "peak_travel_after_request_deg": float(np.max(np.abs(q - q0))),
        "request_to_confirm_ms": (report["confirmed_ns"] - report["pause_ns"]) / 1e6,
    }


class ArchiveProbe(ProbeFollower):
    """No calls to the real connection or camera implementation."""

    def connect(self, calibrate=False):
        self.root.mkdir(parents=True, exist_ok=False)
        self._resources = ExitStack()
        self.sdk_limits = PiperSDKLimits()
        self.bus = SimBus()

    def start_replay(self):
        # As on P02, the camera must keep publishing while the control worker waits for standstill.
        worker = Thread(target=self._replay, name="probe-archive")
        worker.start()
        self._resources.callback(self._stop_reader, worker)

    def _replay(self):
        try:
            slot = time.monotonic_ns()
            index = 0
            while not self._stop.wait(max(0, slot - time.monotonic_ns()) * 1e-9):
                skipped = max(0, (time.monotonic_ns() - slot) // PERIOD)
                slot += skipped * PERIOD
                index += skipped
                self._publish(self._frame(index % 48, slot))
                index += 1
                slot += PERIOD
        except Exception as exc:  # noqa: BLE001 - propagate reader faults via PiperObserver
            self._failure = exc

    def _frame(self, index, slot):
        name = f"{index:06d}.png"
        rgb = cv2.cvtColor(cv2.imread(str(EPISODE / "rgb" / name)), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(str(EPISODE / "depth" / name), cv2.IMREAD_UNCHANGED)
        state = np.asarray(self.rows[index]["state"], dtype=np.float32)
        m = dict.fromkeys(METRICS, 0.0) | {
            "planned_ns": slot,
            "depth_ns": slot,
            "rgb_ns": slot,
            "archive_index": index,
        }
        now = time.monotonic_ns()
        xyz, vec = (self.gpu_geometry or self.workspace.geometry)(
            depth, state[12:15], m
        )
        m["observation_ready_ns"] = time.monotonic_ns()
        m["geometry_ms"] = (m["observation_ready_ns"] - now) / 1e6
        image = SimpleNamespace(snapshot=SimpleNamespace(rgb=rgb, depth=depth))
        return Observation(m, image, state, xyz, vec)


class ProbeStrategy(PiperStrategy):
    def bind_interactive_commands(self, dispatch):
        def key(command):
            if (
                command == "/reset"
                and self.controller.robot.config.home_joint_deg is not None
            ):
                robot = self.controller.robot
                if robot.home_done or "sent_ns" not in robot.report:
                    self.controller.message = "R available once after the probe target"
                    return
            dispatch(command)

        super().bind_interactive_commands(key)

    def run(self, ctx):
        robot = ctx.hardware.robot_wrapper.inner
        if robot.mode == "observe" or robot.used:
            return PiperShadowStrategy.run(self, ctx)
        self.monitor = self.monitor_error = None
        self.finished = Event()
        try:
            super().run(ctx)
        finally:
            self.finished.set()
            if self.monitor is not None:
                self.monitor.join()
        if self.monitor_error:
            raise RuntimeError("probe feedback failed") from self.monitor_error

    def _dispatch(self, ctx, row):
        robot = ctx.hardware.robot_wrapper.inner
        if robot.mode == "observe" or robot.used:
            return
        super()._dispatch(ctx, row)
        if not robot.used or ctx.runtime.shutdown_event.is_set():
            return

        # Use the same pause as P without blocking the control or recording loop.
        def monitor():
            deadline = row["sent_ns"] + 400_000_000
            try:
                while not ctx.runtime.shutdown_event.is_set():
                    if robot.measure() or time.monotonic_ns() >= deadline:
                        self.controller.command("pause")
                        return
                    if self.finished.wait(0.003):
                        return
            except Exception as exc:  # noqa: BLE001 - revoke on any monitor failure and re-raise in run
                self.monitor_error = exc
                self.controller.command("pause")

        self.monitor = Thread(target=monitor, name="probe-pause")
        self.monitor.start()


def build_robot(mode, rows, output, start=None, home=None, opening=None, effort=None):
    if mode not in {"archive", "observe", "live"}:
        raise ValueError("invalid probe transport")
    if mode != "live" and any(x is not None for x in (start, home, opening, effort)):
        raise ValueError("physical parameters only apply to a live test")
    if mode == "live":
        if start is None or len(start) != 6 or not all(math.isfinite(x) for x in start):
            raise ValueError("supply all six verified starting angles")
        if len({x is None for x in (home, opening, effort)}) > 1:
            raise ValueError(
                "manual R requires explicit joint, width and effort settings together"
            )
    if mode == "archive":
        start = home = _SIM_START.copy()
        opening, effort = 12.0, 500
    config = PiperFollowerConfig(
        single_arm=True,
        allow_motion=mode != "observe",
        output=output / mode,
        speed_percent=10,
        home_speed_percent=10,
        home_joint_deg=home,
        home_gripper_width_mm=opening,
        gripper_effort=effort,
    )
    cls = ArchiveProbe if mode == "archive" else ProbeFollower
    robot = cls(config, rows, start, mode)
    if mode == "live" and np.max(np.abs(robot.target_deg - start)) > _START_LIMIT_DEG:
        raise ValueError("start too far from the frame 12 goal")
    robot.rows = rows
    return robot


def authorize(robot):
    if not sys.stdin.isatty():
        raise PermissionError("live probe requires a local interactive terminal")
    robot.check_start()
    print("Start feedback (deg)", np.rad2deg(robot.bus.snapshot()[-1].q))
    print("One joint target (deg)", robot.target_deg)
    phrase = "P02 FRAME 12"
    if robot.config.home_joint_deg is not None:
        phrase += " AND MANUAL HOME"
        print(
            "R permits joints / opening mm / effort:",
            robot.config.home_joint_deg,
            robot.config.home_gripper_width_mm,
            robot.config.gripper_effort,
        )
    else:
        print("R disabled. No gripper command or automatic return.")
    answer = input(
        "Confirm isolated, unloaded P02, clear full path and independent emergency stop ready. "
        f"Type {phrase}: "
    )
    if answer != phrase:
        raise PermissionError("onsite confirmation missing")
    robot.confirmed = True


def mark_preview(preview, mode):
    """Keep production bindings but label the test transport on both the display and help panel."""
    import tkinter as tk

    from lerobot.rollout.strategies.piper_preview import H

    title = {
        "archive": "OFFLINE / Simulated CAN",
        "observe": "READ ONLY / No TX",
        "live": "LIVE P02 / Single target",
        "startup": "LIVE P02 / Home only",
    }[mode]
    preview.window.title(f"{title} | PiPER test | Model output blocked")
    color = "#ff9999" if mode in ("live", "startup") else "#7ae4cf"
    badge = tk.Label(preview.image, text=title, anchor="w", bg="#08111c", fg=color)
    badge.place(x=10, y=2 * H + 3, width=264, height=26)
    badge.lower(preview._help)
    tk.Label(
        preview._help,
        text=f"{title} | Model output blocked",
        anchor="w",
        bg="#101e2c",
        fg=color,
    ).place(x=14, y=4, width=470, height=34)


def prewarm_archive(ws, rows):
    """Load CUDA, RTC, Tk and image codecs before the time-sensitive device readers start."""
    with TemporaryDirectory(prefix="p02-warmup-") as scratch:
        robot = build_robot("archive", rows, Path(scratch))
        robot.config.allow_motion = False
        ctx = make_context(robot, rows, ws, False)
        ctx.runtime.shutdown_event = LinkedEvent(ctx.runtime.shutdown_event)
        cfg = ctx.runtime.cfg.strategy
        cfg.visualize = True
        strategy = PiperStrategy(cfg)
        strategy.preview = strategy.log = None
        robot.connect()
        try:
            robot.start_replay()
            ctx.hardware.robot_wrapper.get_observation()
            strategy.setup(ctx)
            preview = strategy.preview
            preview.window.withdraw()
            preview.bind_commands(lambda _command: None)
            preview.update(robot.sample, None, 0.0)
            torch.cuda.synchronize()
            if robot.bus.packets or robot._failure or ctx.policy.inference.failed:
                raise RuntimeError("offline warmup failed")
        finally:
            strategy.teardown(ctx)


def run(
    mode="archive",
    *,
    output=Path("data/inference/probes"),
    start=None,
    home=None,
    opening=None,
    effort=None,
    offline_driver=None,
):
    if offline_driver is not None and mode != "archive":
        raise PermissionError("automated runs require the in-memory robot")
    if not torch.cuda.is_available():
        raise RuntimeError("run from the CUDA environment")
    _, ws, rows = fixture_inputs()
    robot = build_robot(mode, rows, output, start, home, opening, effort)
    if mode in ("observe", "live"):
        print("Warming up on archived images. Hardware still disconnected.", flush=True)
        prewarm_archive(ws, rows)
        # Reclaim Tk resources on the main thread. No archive queue, worker or
        # policy is reused for the mandatory live observation and RTC warmup.
        gc.collect()
        print("Starting fresh device checks and live warmup.", flush=True)
    ctx = make_context(robot, rows, ws, False)
    ctx.runtime.shutdown_event = LinkedEvent(ctx.runtime.shutdown_event)
    cfg = ctx.runtime.cfg
    cfg.interactive = True
    cfg.duration = 0
    cfg.strategy.visualize = offline_driver is None
    strategy = ProbeStrategy(cfg.strategy)
    strategy.preview = strategy.log = None
    robot.connect()
    try:
        if isinstance(robot, ArchiveProbe):
            robot.start_replay()
        ctx.hardware.robot_wrapper.get_observation()
        strategy.setup(ctx)
        if mode == "live":
            authorize(robot)
        session = InteractiveSession(strategy, ctx)
        strategy.controller = session.controller
        print(
            f"Probe {mode} | {robot.root} | Random model never sent. No automatic home.",
            flush=True,
        )
        if offline_driver is None:
            mark_preview(strategy.preview, mode)
            # Only take commands from the focused preview. No concurrent stdin listener.
            session.controller.serve()
        else:
            offline_driver(session.controller)
        if session.controller.failed:
            raise RuntimeError(session.controller.failure_traceback)
        robot.report["results"] = dict(session.controller.results)
    except BaseException as exc:
        robot.report["error"] = str(exc)
        raise
    finally:
        try:
            strategy.teardown(ctx)
        finally:
            robot.report.update(
                samples=robot.samples,
                home_completed=robot.home_done,
                link=robot.bus.counters,
            )
            (robot.root / "probe.json").write_text(
                json.dumps(robot.report, indent=2, allow_nan=False)
            )
    return robot.root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    transport = parser.add_mutually_exclusive_group()
    transport.add_argument(
        "--check-start",
        action="store_true",
        help="check live P02 feedback only and exit without TX",
    )
    transport.add_argument(
        "--observe", action="store_true", help="real RGB-D and receive-only CAN"
    )
    transport.add_argument(
        "--live",
        action="store_true",
        help="physical movement, requires approved start and on-site confirmation",
    )
    parser.add_argument("--start-deg", type=float, nargs=6)
    parser.add_argument("--home-deg", type=float, nargs=6)
    parser.add_argument("--home-width-mm", type=float)
    parser.add_argument("--home-effort", type=int)
    args = parser.parse_args()
    if args.check_start:
        if any(
            v is not None
            for v in (
                args.start_deg,
                args.home_deg,
                args.home_width_mm,
                args.home_effort,
            )
        ):
            parser.error("--check-start accepts no motion parameters")
        report = check_live_start()
        print(json.dumps(report, indent=2))
        if report["blockers"]:
            raise SystemExit(2)
        return
    mode = "live" if args.live else "observe" if args.observe else "archive"
    run(
        mode,
        start=args.start_deg,
        home=args.home_deg,
        opening=args.home_width_mm,
        effort=args.home_effort,
    )


if __name__ == "__main__":
    main()
