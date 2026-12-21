"""Probe safety boundaries and full production lifecycle, without real devices."""

import gc
import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from lerobot.robots.piper import PiperObserver
from lerobot.rollout.strategies.piper_preview import ShadowPreview
from lerobot.rollout.strategies.piper_session import Phase
from piper_interaction_probe import (
    EPISODE,
    KEYS,
    ArchiveProbe,
    SimBus,
    authorize,
    build_robot,
    fixture_inputs,
    pause_evidence,
    prewarm_archive,
    run,
)
from test_piper_recorder import sample


@pytest.fixture(autouse=True)
def no_devices(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail("hardware access in offline probe")

    monkeypatch.setattr(PiperObserver, "connect", denied)
    monkeypatch.setattr("can.Bus", denied)


@pytest.fixture()
def rows():
    return [None] * 12 + [
        {
            "frame_index": 12,
            "trainable": True,
            "action_valid": True,
            "action_source": "observed",
            "target_q": np.deg2rad([-2.12, 0, 0, 5.638, 15.239, 9.807]).tolist(),
            "target_width_m": 0.0,
            "planned_ns": 123,
        }
    ]


@pytest.mark.parametrize(
    "mode,options",
    [
        ("live", {}),
        ("live", {"start": [0] * 6}),
        ("live", {"start": [float("nan")] * 6}),
        ("live", {"start": [-2, 0, 0, 7, 15, 10], "home": [-2, 0, 0, 7, 15, 10]}),
        ("archive", {"start": [0] * 6}),
        ("observe", {"opening": 0}),
        ("bad", {}),
    ],
)
def test_no_implicit_start_or_home(tmp_path, rows, mode, options):
    with pytest.raises(ValueError):
        build_robot(mode, rows, tmp_path, **options)


def test_different_recording_cannot_change_the_arm_command(tmp_path, rows):
    rows[12]["target_q"][0] += 0.001
    with pytest.raises(ValueError, match="reviewed"):
        build_robot("live", rows, tmp_path, start=[-2, 0, 0, 7, 15, 10])


@pytest.mark.parametrize("mode", ["live", "observe"])
def test_prewarm_failure_precedes_hardware(tmp_path, rows, mode, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        "piper_interaction_probe.fixture_inputs", lambda: ({}, None, rows)
    )
    warmup = Mock(side_effect=RuntimeError("prewarm failure"))
    monkeypatch.setattr("piper_interaction_probe.prewarm_archive", warmup)
    options = {"start": [-2, 0, 0, 7, 15, 10]} if mode == "live" else {}
    with pytest.raises(RuntimeError, match="prewarm failure"):
        run(mode, output=tmp_path, **options)
    warmup.assert_called_once_with(None, rows)
    assert not list(tmp_path.iterdir())


def test_live_start_and_return_require_verified_settings(tmp_path, rows, monkeypatch):
    start = [-2, 0, 0, 7, 15, 10]
    robot = build_robot("live", rows, tmp_path, start=start)
    monkeypatch.setattr("sys.stdin", SimpleNamespace(isatty=lambda: False))
    with pytest.raises(PermissionError, match="terminal"):
        authorize(robot)
    with pytest.raises(PermissionError, match="onsite"), robot.control(lambda: False):
        pytest.fail("live control without confirmation")
    with pytest.raises(PermissionError):
        robot.home(lambda: False)
    robot = build_robot(
        "live", rows, tmp_path, start=start, home=[0] * 6, opening=0, effort=500
    )
    # Exercise the real start checks against simulated feedback only.
    ArchiveProbe.connect(robot)
    try:
        robot.bus.q = robot.bus.goal = np.deg2rad(start)
        with pytest.raises(ValueError, match="SDK-limited"):
            robot.check_start()
        robot.config.home_joint_deg = start
        robot.config.home_gripper_width_mm = 12
        with pytest.raises(ValueError, match="opening"):
            robot.check_start()
        assert not robot.bus.packets
    finally:
        robot.disconnect()


def test_observe_has_no_transmit_transport(tmp_path, rows, monkeypatch):
    robot = build_robot("observe", rows, tmp_path)
    passive = Mock()
    monkeypatch.setattr(PiperObserver, "_open_bus", lambda *args: passive)
    assert robot._open_bus(0) is passive
    assert not robot.config.allow_motion and robot.config.home_joint_deg is None
    with pytest.raises(PermissionError):
        robot.configure()
    with pytest.raises(PermissionError):
        robot.send_action({})
    with pytest.raises(PermissionError):
        robot.home(lambda: False)
    robot.request_pause()
    passive.send.assert_not_called()
    with pytest.raises(PermissionError):
        run("live", offline_driver=Mock())


def test_exactly_one_recorded_target_never_model_or_gripper(tmp_path, rows):
    robot = build_robot("archive", rows, tmp_path)
    assert isinstance(robot, ArchiveProbe)
    robot.connect()
    try:
        robot.prepare_interaction()
        robot.sample = sample(0, sent=False)
        command = dict.fromkeys(KEYS, 42.0)
        robot.sample.metrics.update(
            status="valid",
            deadline_ns=time.monotonic_ns() + 100_000_000,
            candidate=list(command.values()),
        )
        with robot.control(lambda: False):
            applied = robot.send_action(command)
            with pytest.raises(PermissionError):
                robot.send_action(command)
        assert list(applied) == list(KEYS[:6])
        np.testing.assert_allclose(list(applied.values()), rows[12]["target_q"])
        assert [k for k, _ in robot.bus.packets] == [0x151, 0x155, 0x156, 0x157]
        robot.request_pause()
        robot.confirm_pause()
        assert not robot.home_done
        assert [k for k, _ in robot.bus.packets][-2:] == [0x150, 0x150]
        assert robot.bus.counters["tx_delta"] == 0
    finally:
        robot.disconnect()


def test_natural_arrival_never_counts_as_interrupted():
    report = {
        "sent_ns": 1,
        "pause_ns": 20,
        "stop_submitted_ns": 21,
        "confirmed_ns": 200,
        "start_deg": [0] * 6,
        "target_deg": [4, 0, 0, 0, 0, 0],
    }
    samples = [
        {"ns": 12, "deg": [1, 0, 0, 0, 0, 0], "not_at_target": True},
        {"ns": 120, "deg": [4, 0, 0, 0, 0, 0], "not_at_target": False},
    ]
    assert pause_evidence(samples, report)["evidence"] == "inconclusive"
    assert pause_evidence(samples[1:], report)["evidence"] == "insufficient_feedback"
    samples[-1]["deg"][0] = 1.1
    assert pause_evidence(samples, report)["evidence"] == "stopped_short_of_goal"
    samples[0]["deg"][0] = -1
    assert pause_evidence(samples, report)["evidence"] == "inconclusive"
    samples[0]["deg"][0] = 1
    samples[0]["not_at_target"] = False
    assert pause_evidence(samples, report)["evidence"] == "inconclusive"


def drive_memory_session(controller):
    def wait_for(condition, seconds=5):
        deadline = time.monotonic() + seconds
        while not condition():
            assert not controller.failed, controller.failure_traceback
            assert time.monotonic() < deadline, controller.phase
            time.sleep(0.005)

    robot = controller.robot
    assert isinstance(robot, ArchiveProbe)
    worker = threading.Thread(target=controller.serve, daemon=True)
    worker.start()
    try:
        assert controller.command("start")
        wait_for(lambda: controller.phase == Phase.PAUSED, 25)
        assert robot.used == 1 and not robot.home_done
        assert robot.report["evidence"] == "stopped_short_of_goal"
        wait_for(lambda: controller.recorder.count >= 5)
        packets = list(robot.bus.packets)
        assert [k for k, _ in packets] == [0x151, 0x155, 0x156, 0x157, 0x150, 0x150]
        assert controller.command("resume")
        log = controller._strategy.log
        wait_for(lambda: log.segment == 2 and log.count >= 3)
        assert robot.bus.packets == packets
        assert controller.command("end")
        wait_for(lambda: controller.phase == Phase.REVIEW)
        assert controller.command("failure")
        wait_for(lambda: controller.phase == Phase.READY)
        assert not robot.home_done and robot.bus.packets == packets
        assert controller.command("reset")
        wait_for(lambda: controller.phase == Phase.READY)
        assert robot.home_done and robot.bus.packets[-1][0] == 0x159
        assert not controller.command("resume")
        packets = list(robot.bus.packets)
        assert controller.command("start")
        wait_for(lambda: log.segment == 3 and log.count >= 2)
        assert robot.bus.packets == packets
        assert controller.command("end")
        wait_for(lambda: controller.phase == Phase.REVIEW)
        assert controller.command("success")
        wait_for(lambda: controller.phase == Phase.READY)
        assert robot.bus.packets == packets
    finally:
        controller.stop()
        worker.join(20)
    assert not worker.is_alive() and not controller.failed, controller.failure_traceback


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not EPISODE.exists(),
    reason="requires CUDA and archived RGB-D",
)
def test_cuda_probe(tmp_path):
    root = run(output=tmp_path, offline_driver=drive_memory_session)
    report = json.loads((root / "probe.json").read_text())
    assert report["mode"] == "archive" and report["evidence"] == "stopped_short_of_goal"
    assert report["link"]["tx_delta"] == 0 and report["home_completed"]
    assert report["results"] == {"success": 1, "failure": 1}
    folder = root.parent / "task_000_pick_place" / "episode_000001"
    info = json.loads((folder / "metadata.json").read_text())
    assert (
        info["pause_count"] == 1
        and info["outcome"] == "failure"
        and info["dropped_images"] == 0
        and info["missing_slots"] == 0
    )
    rows = pq.read_table(folder / "frames.parquet").to_pylist()
    assert {"running", "stopping", "paused"} <= {r["phase"] for r in rows}
    assert all(
        r["action"] is None for r in rows
    )  # only six joint frames submitted, never a full J7
    assert len(rows) == len(list((folder / "depth").glob("*.png")))
    assert len(rows) == len(list((folder / "rgb").glob("*.png")))


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not EPISODE.exists(),
    reason="requires CUDA and archived RGB-D",
)
def test_default_window_controls_offline(tmp_path, monkeypatch):
    tk = pytest.importorskip("tkinter")
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    window.destroy()
    _, ws, rows = fixture_inputs()
    with monkeypatch.context() as guard:
        guard.setattr(SimBus, "send", lambda *args: pytest.fail("warmup command"))
        prewarm_archive(ws, rows)
        gc.collect()
    assert not any(
        t.name in {"RTCInference", "probe-archive"} for t in threading.enumerate()
    )
    window = tk.Tk()
    window.withdraw()
    monkeypatch.setattr(tk, "Tk", lambda: window)
    refresh = ShadowPreview.refresh
    steps = []
    deadline = time.monotonic() + 60

    def exercise_keys(ui, session):
        refresh(ui, session)
        assert isinstance(session.robot, ArchiveProbe)
        assert "OFFLINE" in ui.window.title()
        assert time.monotonic() < deadline, (steps, session.phase)
        if not hasattr(ui, "photo"):
            return
        assert (ui.photo.width(), ui.photo.height()) == (960, 796)
        if not steps:
            ui._focus(True)
            ui._dispatch("/reset")
            assert session.phase == Phase.READY and not session.robot.bus.packets
            key = "space"
        elif len(steps) == 1 and session.phase == Phase.PAUSED:
            key = "r"
        elif len(steps) == 2 and session.phase == Phase.READY:
            assert session.robot.home_done
            key = "p"
        elif len(steps) == 3:
            assert session.phase == Phase.READY
            key = "q"
        else:
            return
        event = SimpleNamespace(keysym=key, state=0)
        ui._press(event)
        ui._release(event)
        steps.append(key)

    monkeypatch.setattr(ShadowPreview, "refresh", exercise_keys)
    root = run(output=tmp_path)
    report = json.loads((root / "probe.json").read_text())
    assert steps == ["space", "r", "p", "q"]
    assert report["results"] == {"aborted": 1} and report["link"]["tx_delta"] == 0
