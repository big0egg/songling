"""PiPER interaction, cancellation and homing. No real CAN or camera is opened."""

import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from lerobot.robots.piper import (
    MotionCancelledError,
    PiperFollower,
    PiperFollowerConfig,
)
from lerobot.robots.piper.stream import Cycle
from lerobot.rollout import InteractiveSession, LinkedEvent
from lerobot.rollout.configs import PiperStrategyConfig
from lerobot.rollout.strategies.piper import PiperStrategy
from lerobot.rollout.strategies.piper_preview import ShadowPreview
from lerobot.rollout.strategies.piper_session import Phase
from test_piper_follower import attach, target


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail("unexpected hardware")

    monkeypatch.setattr("can.Bus", denied)
    monkeypatch.setattr(PiperFollower, "connect", denied)


def robot_at_home():
    robot = PiperFollower(
        PiperFollowerConfig(
            single_arm=True,
            allow_motion=True,
            gripper_effort=500,
            home_joint_deg=[0.0] * 6,
            home_gripper_width_mm=12,
            home_speed_percent=7,
        )
    )
    attach(robot)
    robot.prepare_interaction()
    robot.bus.snapshot = lambda: [
        Cycle(time.monotonic_ns(), False, np.zeros(6), 0.012, dq=np.zeros(6))
    ]
    return robot


@pytest.mark.parametrize(
    "cfg",
    [
        {"home_joint_deg": [1] * 6},
        {"home_gripper_width_mm": 0},
        {"home_joint_deg": [0] * 5, "home_gripper_width_mm": 20},
        {"home_joint_deg": [np.nan] * 6, "home_gripper_width_mm": 10},
        {"home_speed_percent": 0},
    ],
)
def test_home_configuration(cfg):
    with pytest.raises(ValueError):
        PiperFollowerConfig(**cfg)


def test_no_home_for_clipped_or_missing_target():
    robot = robot_at_home()
    for goal in ([0, -2, 0, 0, 0, 0], None):
        robot.config.home_joint_deg = goal
        with pytest.raises(ValueError):
            robot.home(lambda: False)
    assert not robot.bus.packets


def test_sdk_joint_then_gripper_and_interrupt_before_gripper():
    robot = robot_at_home()
    robot.home(lambda: False)
    keys = [k for k, _ in robot.bus.packets]
    assert keys == [0x151, 0x155, 0x156, 0x157, 0x159]
    assert robot.bus.packets[0][1][2] == 7
    assert int.from_bytes(robot.bus.packets[-1][1][:4], "big") == 12000
    assert not robot._active and not robot._motion_pending
    robot.bus.packets.clear()
    cancel = threading.Event()
    send = robot.bus.send

    def interrupt(key, data):
        send(key, data)
        if key == 0x157:
            cancel.set()

    robot.bus.send = interrupt
    with pytest.raises(MotionCancelledError):
        robot.home(cancel.is_set)
    robot.request_pause()
    robot.request_pause()
    robot.confirm_pause()
    assert [k for k, _ in robot.bus.packets] == [
        0x151,
        0x155,
        0x156,
        0x157,
        0x150,
        0x150,
    ]
    assert [data[:2] for _, data in robot.bus.packets[-2:]] == [
        bytes([0, 1]),
        bytes([0, 6]),
    ]
    assert not robot._failed


def test_partial_group_cancel_never_replayed():
    robot = robot_at_home()
    cancelled = threading.Event()
    send = robot.bus.send

    def interrupt(key, data):
        send(key, data)
        if key == 0x155:
            cancelled.set()

    robot.bus.send = interrupt
    with pytest.raises(RuntimeError, match="partial"), robot.control(cancelled.is_set):
        robot.send_action(target())
    assert robot._failed and "sent_action" not in robot.sample.metrics
    robot.request_pause()
    assert [k for k, _ in robot.bus.packets] == [0x151, 0x155, 0x150, 0x150]
    with pytest.raises(PermissionError), robot.control(lambda: False):
        pytest.fail("partially sent group must latch failure")


def test_motion_bit_or_unstable_feedback_cannot_confirm_stop():
    robot = robot_at_home()
    robot.bus.status = lambda: (bytes.fromhex("0100010001000000"), True)
    with pytest.raises(TimeoutError):
        robot._wait_still(timeout=0.24)
    robot.bus.status = lambda: (bytes.fromhex("0100010000000000"), True)
    robot.bus.snapshot = lambda: [
        Cycle(time.monotonic_ns(), False, np.zeros(6), 0.012, dq=np.ones(6))
    ]
    with pytest.raises(TimeoutError):
        robot._wait_still(timeout=0.24)


def new_session(preview=None):
    robot = robot_at_home()
    strategy = PiperStrategy(PiperStrategyConfig(save_episode=False))
    strategy.log = Mock()
    strategy.preview = preview
    engine = Mock(failed=False, task="pick_place")
    strategy._engine = engine
    wrapper = SimpleNamespace(inner=robot)
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(
            cfg=SimpleNamespace(autosteer_interval_s=0, play_sounds=False),
            shutdown_event=LinkedEvent(threading.Event()),
            cadence_report=None,
        ),
        hardware=SimpleNamespace(robot_wrapper=wrapper),
        policy=SimpleNamespace(inference=engine),
    )
    strategy.on_idle = Mock(side_effect=lambda ctx: time.sleep(0.005))
    strategy.run = Mock(side_effect=lambda ctx: ctx.runtime.shutdown_event.wait(5))
    session = InteractiveSession(strategy, ctx)
    session._print = Mock()
    return session, strategy, robot


def wait_for(test, seconds=4):
    deadline = time.monotonic() + seconds
    while not test():
        assert time.monotonic() < deadline
        time.sleep(0.003)


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_pause_focus_resume_end_label_and_home(outcome):
    session, strategy, robot = new_session()
    ctrl = session.controller
    assert set(session._commands) == {
        "start",
        "reset",
        "end",
        "success",
        "failure",
        "stop",
        "pause",
        "resume",
        "help",
    }
    worker = threading.Thread(target=ctrl.serve, daemon=True)
    worker.start()
    try:
        assert ctrl.start()
        wait_for(lambda: strategy.run.call_count == 1)
        assert not ctrl.reset() and not ctrl.start()
        session._piper_key("/blur")
        assert not ctrl.reset()
        wait_for(lambda: ctrl.phase == Phase.PAUSED)
        assert not ctrl.command("resume")
        session._piper_key("/focus")
        assert ctrl.phase == Phase.PAUSED
        assert ctrl.command("toggle")
        wait_for(lambda: strategy.run.call_count == 2)
        assert ctrl.pauses == 1
        session._piper_key("/space")
        wait_for(lambda: ctrl.phase == Phase.REVIEW)
        assert not ctrl.start() and not ctrl.command("toggle")
        session._handle_line("/" + outcome)
        wait_for(lambda: ctrl.phase == Phase.READY)
        assert ctrl.results[outcome] == 1 and not robot.bus.packets
        assert ctrl.reset()
        wait_for(lambda: ctrl.phase == Phase.HOMING)
        assert not ctrl.command("space")
        wait_for(lambda: ctrl.phase == Phase.READY)
        assert strategy.run.call_count == 2 and not ctrl.command("toggle")
        assert [k for k, _ in robot.bus.packets] == [0x151, 0x155, 0x156, 0x157, 0x159]
        assert ctrl.start()
        wait_for(lambda: strategy.run.call_count == 3)
    finally:
        ctrl.stop()
        worker.join(3)
    assert not worker.is_alive() and not ctrl.failed
    assert ctrl.results["aborted"] == 1


@pytest.mark.parametrize("command", ["toggle", "blur", "end", "stop"])
def test_revoked_during_observation_keeps_the_consumed_frame(command):
    from test_piper_recorder import sample

    session, strategy, robot = new_session()
    ctrl = session.controller
    ctx = ctrl._ctx
    ctx.runtime.cfg.duration = 0
    ctx.policy.policy = Mock()
    robot.sample = sample(0, sent=False)
    frame = sample(1, sent=False)
    rec = Mock(active=True, last_ns=robot.sample.metrics["planned_ns"])
    ctrl.recorder = rec
    ctrl.episode = True

    def receive():
        assert ctrl.command(command)
        # The single-slot reader returns one more observation before the loop
        # sees the stop event. No policy tick or action can use this packet.
        robot.sample = frame
        robot.latest = sample(2, sent=False)
        return {}

    ctx.hardware.robot_wrapper.get_observation = receive
    strategy.run.side_effect = strategy._predict
    assert ctrl.start()
    ctrl._run_motion(Phase.RUNNING)
    rec.capture.assert_called_once_with(frame, "stopping")
    assert not robot.bus.packets
    strategy._engine.get_action.assert_not_called()


@pytest.mark.parametrize("already_saved", [False, True])
def test_pause_never_copies_idle_or_already_recorded_frame(already_saved):
    from test_piper_recorder import sample

    session, strategy, robot = new_session()
    ctrl = session.controller
    robot.sample = sample(0, sent=False)
    ctrl.recorder = Mock(active=True, last_ns=None)

    def run(ctx):
        if already_saved:
            robot.sample = sample(1, sent=False)
            ctrl.recorder.last_ns = robot.sample.metrics["planned_ns"]
        assert ctrl.command("pause")

    strategy.run.side_effect = run
    assert ctrl.start()
    ctrl._run_motion(Phase.RUNNING)
    ctrl.recorder.capture.assert_not_called()


def test_pause_while_observation_blocked_and_r_requires_standstill():
    session, strategy, robot = new_session()
    ctrl = session.controller
    blocked = threading.Event()
    release = threading.Event()

    def run(ctx):
        robot.sample.metrics["deadline_ns"] = time.monotonic_ns() + 100_000_000
        with robot.control(ctx.runtime.shutdown_event.is_set):
            robot.send_action(target())
            blocked.set()
            release.wait(3)

    strategy.run.side_effect = run
    worker = threading.Thread(target=ctrl.serve, daemon=True)
    worker.start()
    try:
        ctrl.start()
        assert blocked.wait(2)
        assert ctrl.command("pause")
        assert [i for i, _ in robot.bus.packets][-2:] == [0x150, 0x150]
        assert (
            ctrl.phase == Phase.PAUSING
            and not ctrl.reset()
            and not ctrl.command("resume")
        )
        release.set()
        wait_for(lambda: ctrl.phase == Phase.PAUSED)
        assert ctrl.reset()
        wait_for(lambda: len(robot.bus.packets) >= 11)
        assert ctrl.command("toggle")
        wait_for(lambda: ctrl.phase == Phase.HOME_PAUSED)
        assert ctrl.results["aborted"] == 1 and not ctrl.command("toggle")
        assert not ctrl.start() and ctrl.reset()
        wait_for(lambda: ctrl.phase == Phase.READY)
        assert strategy.run.call_count == 1
    finally:
        release.set()
        ctrl.stop()
        worker.join(3)
    assert not ctrl.failed


def test_fault_is_terminal():
    session, strategy, robot = new_session()
    strategy.run.side_effect = RuntimeError("CAN fault")
    ctrl = session.controller
    assert ctrl.start()
    ctrl.serve()
    assert ctrl.phase == Phase.FAULT and ctrl.failed and ctrl.results["fault"] == 1
    assert not ctrl.start() and not ctrl.reset() and not ctrl.command("resume")
    assert not robot.bus.packets


def test_window_keys_and_repeat():
    pytest.importorskip("tkinter")
    with (
        patch("tkinter.Tk"),
        patch("tkinter.Label"),
        patch("PIL.ImageTk.PhotoImage"),
        patch("torch.cuda.get_device_name", return_value="mock"),
    ):
        geometry = SimpleNamespace(
            lower=np.zeros(3), upper=np.ones(3), depth_scale=0.001
        )
        preview = ShadowPreview(threading.Event(), geometry, execution=True)
        session, _, _ = new_session(preview)
    ctrl = session.controller
    preview._focus(True)
    key = lambda name: SimpleNamespace(keysym=name, state=0)
    preview._press(key("space"))
    preview._press(key("space"))
    assert ctrl.phase == Phase.RUNNING
    preview._press(key("p"))
    preview._release(key("p"))
    preview._press(key("p"))
    assert ctrl.phase == Phase.PAUSING
    preview._press(key("r"))
    assert ctrl.phase == Phase.PAUSING
    preview._focus(False)
    assert not ctrl.focused
    preview._press(key("Escape"))
    assert ctrl.phase == Phase.EXIT
    preview.close()


@pytest.mark.gpu
@pytest.mark.parametrize("record", [False, True])
def test_cuda_archive_interaction(tmp_path, record):
    import json

    import cv2
    import pyarrow.parquet as pq
    import torch
    from lerobot.processor.piper_geometry.observation import Observation
    from lerobot.rollout.strategies.piper_metrics import METRICS
    from test_piper_execution import EPISODE, make_context, review

    if not torch.cuda.is_available() or not EPISODE.is_dir():
        pytest.skip("needs CUDA and local archive")
    _, ws, rows = review(EPISODE)
    robot = robot_at_home()
    robot.config.output = tmp_path
    robot.root = tmp_path / "session"
    robot.root.mkdir()
    ctx = make_context(robot, rows, ws, False)
    ctx.runtime.shutdown_event = LinkedEvent(ctx.runtime.shutdown_event)
    ctx.runtime.cfg.strategy.save_episode = record
    ctx.runtime.cfg.duration = 0
    ctx.runtime.cfg.interactive = True
    frames = []
    for idx, row in enumerate(rows[:48]):
        name = f"{idx:06d}.png"
        rgb = cv2.cvtColor(cv2.imread(str(EPISODE / "rgb" / name)), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(str(EPISODE / "depth" / name), cv2.IMREAD_UNCHANGED)
        frames.append(
            (
                SimpleNamespace(snapshot=SimpleNamespace(rgb=rgb, depth=depth)),
                np.asarray(row["state"], dtype=np.float32),
            )
        )
    slot = 0
    number = 0

    def observe():
        nonlocal slot, number
        slot = (
            max(slot + 100_000_000, time.monotonic_ns() - 110_000_000)
            if slot
            else time.monotonic_ns()
        )
        if time.monotonic_ns() - slot > 80_000_000:
            slot = time.monotonic_ns()
        time.sleep(max(0, slot - time.monotonic_ns()) / 1e9)
        capture, state = frames[number % len(frames)]
        number += 1
        metrics = dict.fromkeys(METRICS, 0.0) | {
            "planned_ns": slot,
            "depth_ns": slot,
            "rgb_ns": slot,
        }
        xyz, vec = robot.gpu_geometry(capture.snapshot.depth, state[12:15], metrics)
        metrics["observation_ready_ns"] = time.monotonic_ns()
        robot.sample = Observation(metrics, capture, state, xyz, vec)
        return {}

    robot.get_observation = observe
    observe()
    strategy = PiperStrategy(ctx.runtime.cfg.strategy)
    worker = None
    latencies = []
    waiting = []
    try:
        strategy.setup(ctx)
        session = InteractiveSession(strategy, ctx)
        ctrl = session.controller
        write = strategy.log.on_row

        def capture_step(row):
            write(row)
            if row["status"] == "waiting":
                waiting.append(len(latencies))
            if "sent_action" in row:
                latencies.append((row["sent_ns"] - row["depth_ns"]) * 1e-6)
                if len(latencies) == 16:
                    ctrl.command("pause")
                if len(latencies) == 32:
                    ctrl.command("end")

        strategy.log.on_row = capture_step
        worker = threading.Thread(target=ctrl.serve, daemon=True)
        worker.start()
        assert ctrl.start()
        wait_for(lambda: ctrl.phase == Phase.PAUSED or ctrl.failed, 25)
        assert not ctrl.failed, ctrl.failure_traceback
        time.sleep(0.35)
        assert len(latencies) == 16 and ctrl.command("resume")
        wait_for(lambda: ctrl.phase == Phase.REVIEW or ctrl.failed, 10)
        assert not ctrl.failed, ctrl.failure_traceback
        assert ctrl.command("success")
        wait_for(lambda: ctrl.phase == Phase.READY)
    finally:
        if worker is not None:
            ctrl.stop()
            worker.join(20)
        strategy.teardown(ctx)
    assert not worker.is_alive() and not ctrl.failed, ctrl.failure_traceback
    assert set(waiting) == {0, 16}
    assert len(latencies) == 32
    assert not (robot.root / "predictions.jsonl").exists()
    print(
        f"archive record={record} n={len(latencies)} submit_ms={np.percentile(latencies, [50, 95, 99])}"
    )
    if record:
        folder = tmp_path / "task_000_pick_place" / "episode_000001"
        info = json.loads((folder / "metadata.json").read_text())
        saved = pq.read_table(folder / "frames.parquet").to_pylist()
        assert info["outcome"] == "success" and info["pause_count"] == 1
        assert sum(r["action_valid"] for r in saved) == 32
        assert any(r["phase"] == "paused" for r in saved)
        assert all(r["action"] is None for r in saved if r["phase"] == "paused")
        assert (
            len(saved)
            == info["frame_count"]
            == len(list((folder / "depth").glob("*.png")))
        )
        assert info["dropped_images"] == 0
    else:
        assert not (tmp_path / "task_000_pick_place").exists()


def test_disable_between_segments_never_auto_enables():
    robot = robot_at_home()
    with robot.control(lambda: False):
        pass
    robot.bus.status = lambda **kw: (bytes.fromhex("0100010000000000"), False)
    with pytest.raises(RuntimeError, match="lost P02"):
        robot.check_idle()
    with pytest.raises(RuntimeError, match="lost P02"):
        robot.home(lambda: False)
    assert [k for k, _ in robot.bus.packets] == [0x151]


def test_unconfirmed_pause_is_terminal():
    session, strategy, robot = new_session()
    ctrl = session.controller
    robot.confirm_pause = Mock(side_effect=TimeoutError("no standstill"))
    strategy.run.side_effect = lambda ctx: ctrl.command("pause")
    assert ctrl.start()
    ctrl.serve()
    assert (
        ctrl.phase == Phase.FAULT
        and ctrl.failed
        and "no standstill" in ctrl.failure_traceback
    )
    assert not ctrl.command("resume") and not ctrl.reset()
    assert ctrl.results["fault"] == 1


def test_p02_standby_after_pause_locks_out_resume_and_home():
    """Replay the two 0x2A1 states from the physical single-target probe, using memory CAN."""
    session, strategy, robot = new_session()
    ctrl = session.controller

    def run(ctx):
        with robot.control(ctx.runtime.shutdown_event.is_set):
            robot.sample.metrics["deadline_ns"] = time.monotonic_ns() + 100_000_000
            robot.send_action(target())
            robot.bus.status = lambda: (bytes.fromhex("0100010001000000"), True)
            assert ctrl.command("pause")
            robot.bus.status = lambda: (bytes.fromhex("0000010001000000"), True)

    strategy.run.side_effect = run
    assert ctrl.start()
    ctrl.serve()
    assert ctrl.failed and ctrl.phase == Phase.FAULT
    assert "CAN MOVE J" in ctrl.failure_traceback
    assert not ctrl.command("resume") and not ctrl.reset() and not ctrl.start()
    assert [key for key, _ in robot.bus.packets] == [
        0x151,
        0x155,
        0x156,
        0x157,
        0x159,
        0x150,
        0x150,
    ]


def test_actual_session_with_console_and_aborted_trial():
    import os

    session, strategy, _ = new_session()
    fd, out = os.pipe()
    with os.fdopen(fd) as reader, os.fdopen(out, "w", buffering=1) as writer:
        live = InteractiveSession(
            strategy, session.controller._ctx, input_stream=reader
        )
        worker = threading.Thread(target=live.run, daemon=True)
        worker.start()
        try:
            writer.write("/start\n")
            wait_for(lambda: strategy.run.call_count == 1)
            writer.write("/pause\n")
            wait_for(lambda: live.controller.phase == Phase.PAUSED)
            writer.write("/end\n")
            wait_for(lambda: live.controller.phase == Phase.REVIEW)
            writer.write("/reset\n")
            wait_for(lambda: live.controller.phase == Phase.READY)
            assert live.controller.results["aborted"] == 1
            assert not live.controller.command("resume")
        finally:
            writer.write("/stop\n")
            worker.join(3)
    assert not worker.is_alive() and not live.controller.failed


def test_hidden_tk_paints_all_live_states():
    """Exercise real Tk color parsing and photo objects on a desktop, without showing a window."""
    from test_piper_recorder import sample

    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    geometry = SimpleNamespace(lower=np.zeros(3), upper=np.ones(3), depth_scale=0.001)
    try:
        with (
            patch("tkinter.Tk", return_value=root),
            patch("torch.cuda.get_device_name", return_value="mock"),
        ):
            ui = ShadowPreview(threading.Event(), geometry, execution=True)
            session, _, robot = new_session(ui)
        ctrl = session.controller
        obs = sample(0, sent=False)
        obs.xyz = np.zeros((2048, 3))
        obs.vectors = np.zeros((2048, 4))
        robot.latest = obs
        for phase in Phase:
            ctrl.phase = phase
            worker = threading.Thread(target=ui.update, args=(obs, None, 0.0))
            worker.start()
            worker.join(2)
            assert not worker.is_alive()
            ui.refresh(ctrl)
            assert (
                ui._bar_state[0] == phase
                and ui.photo.width() == 960
                and ui.photo.height() == 796
            )
        ctrl.phase = Phase.RUNNING
        ui._focus(True)
        ui._focus(False)
        assert ctrl.phase == Phase.PAUSING
    finally:
        root.destroy()
