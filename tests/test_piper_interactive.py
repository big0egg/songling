"""PiPER lifecycle tests using LeRobot's real stdin listener, without a camera or CAN."""

import json
import os
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pyarrow.parquet as pq
import pytest
from lerobot.inference import SyncInferenceConfig
from lerobot.rollout import InteractiveSession, LinkedEvent
from lerobot.rollout.configs import PiperShadowStrategyConfig
from lerobot.rollout.strategies.piper_metrics import METRICS, ShadowLog
from lerobot.rollout.strategies.piper_preview import ShadowPreview, render
from lerobot.rollout.strategies.piper_shadow import PiperShadowStrategy


def make_session_parts():
    strategy = PiperShadowStrategy(PiperShadowStrategyConfig())
    engine = Mock(failed=False, task="pick_place")
    engine.set_task.return_value = False
    strategy._engine = engine
    strategy.log = Mock()
    strategy.preview = Mock()
    wrapper = Mock(supports_hold=True, hardware_failure=None)
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(
            cfg=SimpleNamespace(autosteer_interval_s=0, play_sounds=False),
            shutdown_event=LinkedEvent(threading.Event()),
            cadence_report=None,
        ),
        hardware=SimpleNamespace(
            robot_wrapper=wrapper, initial_position={"j1.pos": 1.0}
        ),
        policy=SimpleNamespace(inference=engine),
    )
    return strategy, ctx


def test_only_four_commands_and_repeatable_runs():
    strategy, ctx = make_session_parts()
    engine = ctx.policy.inference
    wrapper = ctx.hardware.robot_wrapper
    idle = threading.Event()
    running = threading.Event()

    def predict(ctx):
        running.set()
        assert ctx.runtime.shutdown_event.wait(5)

    strategy._predict = Mock(side_effect=predict)
    strategy.preview.update.side_effect = lambda *_: idle.set()
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd) as reader, os.fdopen(write_fd, "w", buffering=1) as writer:
        session = InteractiveSession(strategy, ctx, input_stream=reader)
        assert set(session._commands) == {"start", "reset", "stop", "help"}
        session._print = Mock()
        thread = threading.Thread(target=session.run, daemon=True)
        thread.start()
        try:
            assert idle.wait(3)
            strategy._predict.assert_not_called()
            for name in ("subtask", "vqa", "autosteer"):
                assert f"/{name}" not in session._render_banner()
                session._handle_line(f"/{name} test")
                assert "Unknown command" in session._print.call_args.args[0]
            engine.set_task.assert_not_called()
            engine.ask.assert_not_called()
            engine.start_autosteer.assert_not_called()
            writer.write("/help\n/start\n")
            assert running.wait(3)
            idle.clear()
            running.clear()
            writer.write("/reset\n")
            assert idle.wait(3)
            assert not session.controller.running
            assert not ctx.runtime.shutdown_event.parent.is_set()
            writer.write("/start\n")
            assert running.wait(3)
            writer.write("/stop\n")
            thread.join(3)
            assert not thread.is_alive() and not session.controller.failed
            assert strategy._predict.call_count == 2
            assert strategy.log.begin.call_count == strategy.log.end.call_count == 2
            assert engine.resume.call_count == 2
            engine.stop_autosteer.assert_not_called()
            engine.set_task.assert_not_called()
            engine.pump_query.assert_not_called()
            wrapper.hold.assert_not_called()
            wrapper.send_action.assert_not_called()
            assert all(
                "holding" not in c.args[0] and "returning" not in c.args[0]
                for c in session._print.call_args_list
            )
        finally:
            ctx.runtime.shutdown_event.parent.set()
            thread.join(3)


def test_capture_failure_while_waiting_is_terminal():
    strategy, ctx = make_session_parts()
    ctx.hardware.robot_wrapper.get_observation.side_effect = RuntimeError(
        "camera disconnected"
    )
    session = InteractiveSession(strategy, ctx)
    session.controller.serve()
    assert session.controller.failed and session.controller.stopped
    assert "camera disconnected" in session.controller.failure_traceback
    strategy.log.begin.assert_not_called()


def test_preview_keys_share_session_commands_and_ignore_repeats():
    pytest.importorskip("tkinter")
    strategy, ctx = make_session_parts()
    geometry = SimpleNamespace(lower=np.zeros(3), upper=np.ones(3), depth_scale=0.001)
    shutdown = ctx.runtime.shutdown_event.parent
    with (
        patch("tkinter.Tk"),
        patch("tkinter.Label"),
        patch("PIL.ImageTk.PhotoImage"),
        patch("torch.cuda.get_device_name", return_value="test"),
    ):
        preview = strategy.preview = ShadowPreview(shutdown, geometry)
        session = InteractiveSession(strategy, ctx)
    session._print = Mock()
    session.controller.start = Mock(return_value=True)
    session.controller.reset = Mock(return_value=False)
    session.controller.stop = Mock()
    space = SimpleNamespace(keysym="space", state=0)
    preview._press(SimpleNamespace(keysym="r", state=4))  # Ctrl+R
    session.controller.reset.assert_not_called()
    preview._press(space)
    preview._press(space)
    preview._release(space)
    preview._press(space)  # X11 repeat before the release callback runs.
    session.controller.start.assert_called_once()
    preview.window.after_cancel.assert_called_once()
    preview._clear_keys()  # Window lost focus before the physical release.
    preview._press(SimpleNamespace(keysym="R", state=1))
    session.controller.reset.assert_called_once()
    preview._press(space)
    assert session.controller.start.call_count == 2
    preview._help.winfo_manager.return_value = ""
    preview._press(SimpleNamespace(keysym="h", state=0))
    preview._help.place.assert_called_once()
    assert "/start" in session._print.call_args.args[0]
    preview._press(SimpleNamespace(keysym="Escape", state=0))
    session.controller.stop.assert_called_once()
    assert not shutdown.is_set()
    preview.close()


def test_noninteractive_preview_keeps_quit_without_session():
    pytest.importorskip("tkinter")
    shutdown = threading.Event()
    geometry = SimpleNamespace(lower=np.zeros(3), upper=np.ones(3), depth_scale=0.001)
    with (
        patch("tkinter.Tk"),
        patch("tkinter.Label"),
        patch("torch.cuda.get_device_name", return_value="test"),
    ):
        preview = ShadowPreview(shutdown, geometry)
    preview._press(SimpleNamespace(keysym="space", state=0))
    assert not shutdown.is_set()
    preview._press(SimpleNamespace(keysym="q", state=0))
    assert shutdown.is_set()
    preview.close()


def test_idle_preview_without_action_or_network_timings():
    snap = SimpleNamespace(
        rgb=np.zeros((48, 64, 3), np.uint8), depth=np.ones((48, 64), np.uint16)
    )
    sample = SimpleNamespace(
        capture=SimpleNamespace(snapshot=snap),
        metrics={},
        xyz=np.zeros((8, 3)),
        vectors=np.zeros((8, 4)),
        state=np.zeros(23),
    )
    frame = render(sample, None, [], np.zeros(3), 0.0, 0.0, 0.001, "GPU")
    assert frame.shape == (796, 960, 3)


@pytest.mark.parametrize("segments", [0, 2])
def test_segment_log_excludes_waiting(tmp_path, segments):
    cfg = SimpleNamespace(
        strategy=PiperShadowStrategyConfig(),
        inference=SyncInferenceConfig(),
        interactive=True,
        fps=10,
        tf32=False,
        robot=SimpleNamespace(interface="can0", single_arm=True),
        policy=SimpleNamespace(
            pretrained_path="model",
            n_obs_steps=1,
            type="flowdp3",
            action_key="action_joint",
            ablation="D",
        ),
    )
    robot = SimpleNamespace(
        root=tmp_path,
        workspace=SimpleNamespace(profile={"calibration_id": "test"}),
        gpu_geometry=None,
        sdk_limits=SimpleNamespace(metadata={}),
        overwritten=12,
        bus=SimpleNamespace(counters={"tx_delta": 0}),
    )
    with (
        patch("torch.cuda.get_device_name", return_value="test"),
        patch("torch.cuda.max_memory_allocated", return_value=0),
    ):
        log = ShadowLog(robot, cfg, cuda_graphs=False)
        for segment in range(segments):
            robot.overwritten += 900
            log.begin(robot)
            assert log.count == 0
            for i in range(2):
                t = segment * 60_000_000_000 + i * 100_000_000
                log.write(
                    dict.fromkeys(METRICS, 1)
                    | {
                        "status": "valid",
                        "planned_ns": t,
                        "ready_ns": t + 1_000_000,
                        "action_index": i,
                        "network_ms": None if i else 1,
                        "state": [0.0] * 23,
                        "tcp": [[0.0, 0.0, 0.0]] * 8,
                    }
                )
            log.end(robot)
        robot.overwritten += 500
        log.finish(robot)
    report = json.loads((tmp_path / "summary.json").read_text())
    assert report["segments"] == segments
    assert report["missing_slots"] == report["overwritten"] == 0
    assert report["network_calls"] == segments
    if segments:
        assert report["slot_hz"] == report["on_time_hz"] == 10
        assert report["prediction_hz"] == 5
        assert pq.read_table(tmp_path / "predictions.parquet")[
            "segment"
        ].to_pylist() == [1, 1, 2, 2]
