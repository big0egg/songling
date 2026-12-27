"""Exercise the live-format recorder and LeRobot v3 export entirely offline."""

import gzip
import io
import json
import shutil
import struct
import threading
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from lerobot.cameras.realsense.rgbd_snapshot import mock_snapshot
from lerobot.cameras.realsense.rgbd_stream import Capture, HostClock, frameset
from lerobot.common.piper import ACTION_EE, ACTION_JOINT, CLOUD, DISTANCE, STATE
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.piper import DEPTH, PiperTask, PiperTrainingView, load_task
from lerobot.datasets.piper.real_recorder import RawEpisode
from lerobot.datasets.piper.replay import (
    REPO_ID,
    export,
    observation,
    review,
    task_episodes,
)
from lerobot.datasets.piper.synchronizer import PERIOD, HoldRule
from lerobot.policies import FlowDP3Config
from lerobot.processor.piper_geometry.calibration import Workspace, digest
from lerobot.robots.piper.stream import read_log
from lerobot.scripts import piper_record, piper_replay
from lerobot.scripts.piper_record import PassiveLog, _Archive, run
from lerobot.scripts.piper_replay import plot

from calibration.workspace import make_profile

pytest.importorskip("can")
pytest.importorskip("piper_sdk")
CONFIG = {
    "fps": 10,
    "queue_capacity": 4,
    "max_sync_ms": 10,
    "max_action_delay_ms": 100,
}
TASK = PiperTask(7, "synthetic", "Synthetic V0.3")
LINK = {"tx_delta": 0, "rx_dropped": 0, "rx_errors": 0}
START = 1_000_000_000
ZERO = bytes(8)


def fixture_workspace(num_points=2048):
    profile = {
        "schema": "piper-workspace-v3",
        "status": "synthetic",
        "camera": {
            "fps": 30,
            "depth_scale_m": 0.0010000000474974513,
            "depth": {
                "width": 640,
                "height": 480,
                "coeffs": [0] * 5,
                "fx": 600,
                "fy": 600,
                "cx": 319.5,
                "cy": 239.5,
            },
        },
        "T_B_D": np.eye(4).tolist(),
        "T_E_G": np.eye(4).tolist(),
        "crop": {
            "lower": [-0.2, -0.2, 0.6],
            "upper": [0.2, 0.2, 0.8],
            "voxel_size": 0.008,
            "num_points": num_points,
        },
    }
    return Workspace(profile | {"calibration_id": digest(profile)})


def fake_log(n):
    def line(t, k, payload):
        return f"({t / 1e6:.6f}) can0 {k:03X}#{payload.hex()}\n"

    for index in range(-1, 20 * n + 2):
        t = 1_000_000 + 5000 * index
        payload = {
            0x2A8: struct.pack(">ihBB", -140, -103, 0x40, 0),
            0x2A2: struct.pack(">ii", 200000, 0),
        }
        for j, k in enumerate([*range(0x2A1, 0x2A9), *range(0x251, 0x257)]):
            yield line(t + 100 * j, k, payload.get(k, ZERO))
        if index >= 0 and index // 20 != 2 and index % 20 in (0, 16):
            for j, k in enumerate([0x155, 0x156, 0x157, 0x159]):
                data = {
                    0x155: struct.pack(">ii", index, 0),
                    0x159: struct.pack(">ihBB", -1000, 0, 1, 0),
                }
                yield line(t + 2000 + 100 * j, k, data.get(k, ZERO))


def capture(i):
    return Capture(
        mock_snapshot(START + i * PERIOD, 640, 480),
        {"color_frame": i * 3, "depth_frame": i * 3 + 5},
    )


def record(root, n=19, num_points=2048, workspace=None, task=TASK):
    episode = RawEpisode(
        root, workspace or fixture_workspace(num_points), CONFIG, 0, task
    )
    try:
        with gzip.open(root / "can.log.gz", "wt") as log:
            log.writelines(fake_log(n))
        _, events = read_log(root / "can.log.gz")
        feedback = [e for e in events if not e.target]
        for i in range(n):
            episode.submit(START + i * PERIOD, capture(i), feedback)
            episode.queue.join()
        result = episode.finish("success", LINK)
        assert (
            result["slots"] == result["observations"] == n
            and result["trainable"] == n - 1
        )
    finally:
        episode.close()


def test_nominal_fingertip_recording_and_export(tmp_path, monkeypatch):
    fixture = fixture_workspace().profile
    root = Path(__file__).resolve().parents[1]
    tool = json.loads((root / "configs/robot/piper_gripper.json").read_text())
    meta = {
        **fixture["camera"],
        "serial": "test",
        "arm": "P02",
        "session": "test",
        "board": {},
        "color": {},
        "T_C_D": np.eye(4).tolist(),
    }
    solution = {
        "status": "candidate",
        "fit_sha256": "test",
        **{k: np.eye(4).tolist() for k in ("T_B_C", "T_B_D", "T_E_M")},
    }
    (tmp_path / "candidate.json").write_text(json.dumps(solution))
    report = {"holdout_summary": {}, "mount_review_ids_over_5mm_or_1deg": []}
    with (
        patch("calibration.workspace.cal.load_session", return_value=(meta, [])),
        patch("calibration.workspace.verify", return_value=report),
    ):
        with pytest.raises(ValueError, match="fingertip"):
            make_profile(tmp_path, fixture["crop"], for_recording=True)
        with pytest.raises(ValueError, match="review"):
            Workspace(make_profile(tmp_path, fixture["crop"])).require_real()
        profile = make_profile(tmp_path, fixture["crop"], tool, for_recording=True)
    ws = Workspace(profile)
    assert (
        profile["status"] == "demonstration" and profile["tcp"]["method"] == "nominal"
    )
    assert profile["independent_check"] == "skipped"
    np.testing.assert_array_equal(ws.tool[:3, 3], [0, 0, 0.1425])
    monkeypatch.chdir(tmp_path)
    Path("configs").mkdir()
    shutil.copyfile(root / "configs/tasks.yaml", "configs/tasks.yaml")
    Path("data/runs/v03").mkdir(parents=True)
    Path("data/runs/v03/workspace.json").write_text(json.dumps(profile))
    task, settings = load_task(1)
    pipe = Mock()
    with (
        patch("sys.argv", ["piper_record", "--live", "--task_id", "1"]),
        patch.object(piper_record, "_link"),
        patch("tkinter.Tk"),
        patch("calibration.d435i.camera") as camera,
        patch.object(piper_record, "Display") as display,
        patch.object(
            piper_record, "wait_for_fresh_rgbd", return_value=(None, 90, None)
        ) as warmup,
        patch.object(piper_record, "run") as loop,
    ):
        camera.return_value.__enter__.return_value = (pipe, ws.camera)
        piper_record.main()
        warmup.assert_called_once_with(
            pipe, on_wait=display.return_value.process_wait_events
        )
        _, _, chosen_ws, config, base, selected, _ = loop.call_args.args
        assert chosen_ws.profile == profile and selected == task
        assert base == Path("data/runs") and config == settings
    raw = base / "task_001_stack_blocks/episode_000001"
    record(raw, n=5, workspace=ws, task=task)
    _, saved, rows = review(raw)
    assert saved.profile == profile
    np.testing.assert_allclose(rows[0]["state"][12:15], [0.2, 0, 0.1425], atol=1e-6)
    with patch("sys.argv", ["piper_replay", "--task_id", "1", "--export"]):
        piper_replay.main()
    dataset = Path("data/datasets/task_001_stack_blocks")
    manifest = json.loads((dataset / "meta/piper.json").read_text())
    assert manifest["task_id"] == 1 and manifest["task_name"] == "stack_blocks"
    assert manifest["calibration"] == profile
    assert [s["length"] for s in manifest["segments"]] == [2, 2]
    view = PiperTrainingView.from_task_id(1, FlowDP3Config())
    item = view.dataset[0]
    assert item["task_id"].item() == 1 and item["task_index"].item() == 0
    assert item["task"] == task.description and "task_id" not in view[0]


def test_task_numbering_and_selection(tmp_path):
    task, _ = load_task(0)
    assert task.directory == "task_000_pick_place"
    directory = tmp_path / task.directory
    (directory / "episode_000004").mkdir(parents=True)
    ws = fixture_workspace()
    for expected in ("episode_000005", "episode_000006"):
        ep = RawEpisode.start(tmp_path, ws, CONFIG, 0, task)
        ep.close()
        assert ep.root == directory / expected
    other, _ = load_task(2)
    ep = RawEpisode.start(tmp_path, ws, CONFIG, 0, other)
    ep.close()
    assert ep.root == tmp_path / "task_002_open_drawer/episode_000001"
    snapshot = ws.profile | {"status": "diagnostic"}
    del snapshot["calibration_id"]
    diag = Workspace(snapshot | {"calibration_id": digest(snapshot)})
    ep = RawEpisode.start(tmp_path, diag, CONFIG, 0, task)
    ep.close()
    assert ep.root == directory / "diagnostic/episode_000001"
    success = directory / "episode_000007"
    record(success, n=4, task=task)
    failed = directory / "episode_000008"
    failed.mkdir()
    meta = json.loads((success / "metadata.json").read_text())
    (failed / "metadata.json").write_text(json.dumps(meta | {"outcome": "failed"}))
    assert task_episodes(tmp_path, task, successful_only=True) == [success]
    assert task_episodes(tmp_path, task, successful_only=False) == [success, failed]
    (failed / "metadata.json").write_text(json.dumps(meta | {"task_id": 2}))
    with pytest.raises(ValueError, match="one task"):
        export([success, failed], tmp_path / "mixed", synthetic=True)
    with pytest.raises(ValueError, match="differs"):
        task_episodes(tmp_path, task, successful_only=False)


def test_invalid_task_before_hardware(tmp_path):
    with (
        patch("sys.argv", ["piper_record", "--live", "--task_id", "99"]),
        patch.object(piper_record, "_link") as link,
        pytest.raises(SystemExit) as exc,
    ):
        piper_record.main()
    assert exc.value.code == 2
    link.assert_not_called()
    with pytest.raises(ValueError, match="invalid task name"):
        PiperTask(0, "../test", "Not a safe task directory")
    config = tmp_path / "tasks.yaml"
    config.write_text("tasks:\n  0: {}\n  0: {}\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_task(0, config)


@pytest.mark.parametrize("num_points", [512, 2048])
def test_real_format_roundtrip(tmp_path, num_points):
    raw = tmp_path / "raw"
    record(raw, num_points=num_points)
    meta, ws, rows = review(raw)
    assert ws.geometry.num_points == num_points
    assert (
        meta["slots"] == 19
        and rows[2]["observation_valid"]
        and not rows[2]["action_valid"]
    )
    assert np.isnan(rows[2]["action_raw"]).all()
    assert rows[0]["target_corrected"] and rows[0]["feedback_corrected"]
    assert rows[0]["state"][21] == 0 and rows[0]["state"][22] == pytest.approx(-0.103)
    plot(observation(raw, ws, rows[2]), tmp_path / "check.png")
    with pytest.raises(ValueError, match="review"):
        export([raw], tmp_path / "real")
    dest = tmp_path / "base"
    manifest = export([raw], dest, synthetic=True)
    assert [s["length"] for s in manifest["segments"]] == [2, 16]
    data = LeRobotDataset(
        REPO_ID, root=dest, video_backend="pyav", depth_output_unit="mm"
    )
    assert len(data) == 18 and data[2]["aux.original_frame_index"].item() == 3
    for i in (0, 1, 2, 17):
        item = data[i]
        assert item[STATE].shape == (23,)
        assert item[CLOUD].shape == (num_points, 3)
        assert item[DISTANCE].shape == (num_points, 4)
        assert item[ACTION_EE][-1].item() == item[ACTION_JOINT][-1].item() == 0
        np.testing.assert_allclose(
            item[ACTION_EE][:9],
            ws.target_pose(item[ACTION_JOINT][:6].numpy()),
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            item[DEPTH].squeeze().numpy(), capture(i + int(i >= 2)).snapshot.depth
        )
    for key in (ACTION_EE, ACTION_JOINT):
        view = PiperTrainingView(
            dest, FlowDP3Config(action_key=key, num_points=num_points), repo_id=REPO_ID
        )
        assert view[1]["action_is_pad"].tolist() == [False] + [True] * 15
        assert not view[2]["action_is_pad"].any()
        np.testing.assert_array_equal(view[2]["action"][0], data[2][key])
        np.testing.assert_array_equal(view[2]["action"][-1], data[17][key])
        assert view[3]["action_is_pad"].tolist() == [False] * 15 + [True]
    repaired = tmp_path / "repaired"
    rule = HoldRule("synthetic", 150, 0.1, 0.1, 0.3)
    result = export([raw], repaired, rule, synthetic=True)
    assert result["segments"][0]["length"] == 19
    held = LeRobotDataset(REPO_ID, root=repaired, video_backend="pyav")[2]
    assert (
        held["aux.action_held"].item() == 1 and held["aux.action_observed"].item() == 0
    )
    assert held["aux.time_target_ns"].item() == START + 182_000_000
    assert held[ACTION_JOINT][0].item() == pytest.approx(np.deg2rad(0.036))
    assert review(raw)[2][2]["action_source"] == "unresolved"
    with pytest.raises(FileExistsError):
        export([raw], dest, synthetic=True)


def test_queue_full_journal_and_missing_slots(tmp_path):
    root = tmp_path / "overflow"
    episode = RawEpisode(
        root, fixture_workspace(), CONFIG | {"queue_capacity": 1}, 0, TASK
    )
    started, release = threading.Event(), threading.Event()
    original = episode._store

    def wait(*args):
        started.set()
        release.wait(4)
        original(*args)

    episode._store = wait
    try:
        episode.submit(START, capture(0), [])
        assert started.wait(2)
        episode.submit(START + PERIOD, capture(1), [])
        episode.submit(START + 2 * PERIOD, capture(2), [])
        assert episode.latest_preview.row["observation_error"] == "queue_full"
        episode.submit(START + 3 * PERIOD, None, [])
    finally:
        release.set()
        episode.abort("interrupted")
    assert [r["observation_error"] for r in episode.rows] == [
        "feedback_unbracketed"
    ] * 2 + ["queue_full", "missing_frameset"]
    # The older writer finishes after the missing slot. It must not rewind the display.
    assert episode.latest_preview.row["frame_index"] == 3
    assert episode.latest_preview.capture is None
    assert episode.latest_preview.xyz is None
    assert episode.invalid_observations == 4
    assert not (root / "metadata.json").exists()
    assert json.loads((root / "aborted.json").read_text())["slots"] == 4
    for line in (root / "journal.jsonl").read_text().splitlines():
        assert "frame_index" in json.loads(line)


@pytest.mark.parametrize("count", [512, 2048])
def test_preview_uses_saved_slot_and_clears_invalid_cloud(tmp_path, count):
    source = tmp_path / "source.log"
    source.write_text("".join(fake_log(2)))
    _, events = read_log(source)
    ws = fixture_workspace(count)
    renderer = piper_record.RecordingRenderer(ws)
    root = tmp_path / "preview"
    episode = RawEpisode(root, ws, CONFIG, 0, TASK)
    first, live = capture(0), capture(1)
    live.snapshot.rgb.fill(0)
    live.snapshot.depth.fill(0)
    try:
        assert episode.latest_preview is None
        idle = renderer.render(live, None, 0)
        episode.submit(START, first, [e for e in events if not e.target])
        episode.queue.join()
        preview = episode.latest_preview
        assert preview.capture is first and preview.row["frame_index"] == 0
        assert preview.xyz.shape == (count, 3) and preview.vectors.shape == (count, 4)
        frame = renderer.render(live, preview, 0)
        rotated = renderer.render(live, preview, 0.8)
        top = renderer.HEADER + piper_record.H
        assert frame.shape == idle.shape == (2 * top, 2 * piper_record.W, 3)
        # The latest camera exposure is black. Both upper panels must use the stored one.
        for x in (0, piper_record.W):
            assert frame[renderer.HEADER : top, x : x + piper_record.W].any()
            assert not np.array_equal(
                frame[top:, x : x + piper_record.W],
                rotated[top:, x : x + piper_record.W],
            )
        np.testing.assert_array_equal(frame[:top], rotated[:top])
        np.testing.assert_array_equal(
            preview.xyz, np.load(root / "point_cloud/000000.npy")
        )
        np.testing.assert_array_equal(
            preview.vectors, np.load(root / "vector_distance/000000.npy")
        )

        episode.submit(START + PERIOD, live, [])
        episode.queue.join()
        invalid = episode.latest_preview
        assert invalid.row["observation_error"] == "feedback_unbracketed"
        assert invalid.xyz is None and invalid.vectors is None
        assert episode.invalid_observations == 1
        failed = renderer.render(first, invalid, 0)
        assert not failed[renderer.HEADER : top].any()
        assert not np.any(np.all(failed[top:] == piper_record.GREEN, axis=2))
        episode.submit(START + 2 * PERIOD, None, [])
        missing = renderer.render(first, episode.latest_preview, 0)
        assert not np.any(np.all(missing[top:] == piper_record.GREEN, axis=2))
        np.testing.assert_array_equal(
            missing[renderer.HEADER : top], renderer.base[renderer.HEADER : top]
        )
    finally:
        episode.close()


def test_preview_pause_rotate_and_resume_without_hardware():
    ws = fixture_workspace()
    window = Mock()
    cap = capture(0)
    episode = Mock(latest_preview=None, invalid_observations=0)
    with patch("tkinter.Label"), patch("PIL.ImageTk.PhotoImage") as photo:
        view = piper_record.Display(window, ws)
        view.poll(cap, "idle")
        assert photo.call_count == 1
        view.command("p")
        episode.latest_preview = piper_record.RecordingPreview(
            {"frame_index": 1, "observation_error": "missing_frameset"}, None
        )
        view.poll(cap, "recording", episode)
        assert photo.call_count == 1
        view.command("p")
        view.poll(cap, "recording", episode)
        assert view.shown is episode.latest_preview and photo.call_count == 2
        yaw = view.yaw
        view.command("s")
        view.command("left")
        assert view.yaw < yaw and view.poll(cap, "review", episode) == "s"
        assert photo.call_count == 3
        view.command("right")
        assert view.yaw == pytest.approx(yaw)
        view.poll(cap, "idle")
        assert view.shown is None


def test_write_failure_has_no_commit_marker(tmp_path):
    root = tmp_path / "disk"
    episode = RawEpisode(root, fixture_workspace(), CONFIG, 0, TASK)
    with patch("lerobot.datasets.piper.real_recorder.cv2.imwrite", return_value=False):
        episode.submit(START, capture(0), [])
        with pytest.raises(OSError):
            episode.abort("disk error")
    assert (
        episode.rows[0]["observation_error"] == "write_failed"
        and not (root / "metadata.json").exists()
    )
    with pytest.raises(FileExistsError):
        RawEpisode(root, fixture_workspace(), CONFIG, 0, TASK)


def test_no_link_changes(tmp_path):
    link = {
        "ifindex": 1,
        "stats64": {
            "rx": {"packets": 1, "errors": 0, "dropped": 0},
            "tx": {"packets": 0},
        },
    }
    with (
        patch(
            "lerobot.scripts.piper_record._link",
            side_effect=[link, link | {"ifindex": 2}],
        ),
        pytest.raises(RuntimeError),
    ):
        PassiveLog(tmp_path, "can0", 0)._check()
    text = "".join(fake_log(1))
    log, stamps = io.StringIO(), io.BytesIO()
    assert "".join(_Archive(io.StringIO(text), log, stamps)) == log.getvalue() == text
    assert len(stamps.getvalue()) == 8 * len(text.splitlines())


def test_reject_tampered_workspace():
    ws = fixture_workspace()
    with pytest.raises(ValueError, match="hash"):
        Workspace(ws.profile | {"status": "reviewed"})


def fake_frameset(i):
    frames = Mock()
    snap = capture(i).snapshot
    for sensor, image in (
        (frames.get_color_frame(), snap.rgb),
        (frames.get_depth_frame(), snap.depth),
    ):
        sensor.get_data.return_value = image
        sensor.get_timestamp.return_value = snap.depth_ns / 1e6
        sensor.get_frame_timestamp_domain.return_value = "timestamp_domain.global_time"
        sensor.get_frame_number.return_value = i * 3 + 5
    return frames


def test_capture_clock_checks():
    clock = HostClock(START, START // 2)
    received = HostClock(START + 30_000_000, START // 2 + 30_000_000)
    frames = fake_frameset(0)
    cap = frameset(frames, clock, received)
    assert cap.snapshot.depth_ns == START // 2
    assert cap.metadata["depth_source_ns"] == START
    with pytest.raises(ValueError, match=r"clock step.*clock_drift_ms=500.000"):
        frameset(frames, clock, HostClock(START, START))
    frames.get_depth_frame().get_frame_timestamp_domain.return_value = "hardware_clock"
    with pytest.raises(ValueError, match="global_time"):
        frameset(frames, clock, received)


@pytest.mark.parametrize("age_ms", [-11, 201])
def test_preview_recovers_only_after_three_fresh_pairs(age_ms, capsys):
    pipe, view = Mock(), Mock()
    frames = [fake_frameset(i) for i in (0, 1, 2, 3, 4, 5)]
    frames[0].get_depth_frame().get_timestamp.return_value -= age_ms
    # A future RGB timestamp breaks the streak even with a valid depth frame.
    frames[2].get_color_frame().get_timestamp.return_value += 50
    pipe.wait_for_frames.side_effect = frames
    clocks = [
        HostClock(t, t) for t in (START + i * PERIOD for i in (0, 0, 0, 1, 2, 3, 4, 5))
    ]
    with patch.object(HostClock, "now", side_effect=clocks):
        cap = piper_record._preview_frame(pipe, view)
    assert cap.snapshot.depth_ns == START + 5 * PERIOD
    assert view.process_wait_events.call_count == 5
    view.waiting.assert_called_once()
    output = capsys.readouterr().out
    assert f"depth_age_ms={age_ms:.3f}" in output and "clock_drift_ms=0.000" in output


def test_preview_persistent_stale_frame_times_out_without_recording(tmp_path):
    pipe, view = Mock(), Mock()
    pipe.wait_for_frames.return_value = fake_frameset(0)
    times = (START + x * PERIOD for x in (4, 4, 4, 14, 24, 34))
    with (
        patch.object(HostClock, "now", side_effect=[HostClock(t, t) for t in times]),
        patch.object(piper_record, "PassiveLog") as bus,
        pytest.raises(
            TimeoutError, match=r"preview recovery.*depth_age_ms=.*clock_drift_ms="
        ),
    ):
        run(pipe, view, fixture_workspace(), CONFIG, tmp_path, TASK, None)
    bus.assert_not_called()
    view.poll.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_preview_wait_ignores_start_and_keeps_quit_responsive():
    with patch("tkinter.Label"), patch("PIL.ImageTk.PhotoImage"):
        view = piper_record.Display(Mock(), fixture_workspace())
        view.command("space")
        view.waiting("预热")
        assert view.key is None
        view.command("q")
        with pytest.raises(piper_record._PreviewClosedError):
            view.process_wait_events()


def test_recording_still_rejects_stale_frame_without_preview_retry(tmp_path):
    pipe, view = Mock(), Mock()
    pipe.wait_for_frames.side_effect = [fake_frameset(0), fake_frameset(0)]
    view.poll.return_value = "space"
    clock = HostClock(START, START)
    late = HostClock(START + 201_000_000, START + 201_000_000)
    with (
        patch.object(HostClock, "now", side_effect=[clock, clock, clock, late]),
        patch.object(piper_record, "PassiveLog"),
        patch.object(piper_record, "wait_for_fresh_rgbd") as recover,
        pytest.raises(piper_record.FrameSyncError, match="depth_age_ms=201.000"),
    ):
        run(
            pipe,
            view,
            fixture_workspace(),
            CONFIG | {"interface": "can0"},
            tmp_path,
            TASK,
            None,
        )
    recover.assert_not_called()
    root = tmp_path / "task_007_synthetic/episode_000001"
    assert (root / "aborted.json").exists()
    assert not (root / "metadata.json").exists()


def test_operator_loop_no_hardware(tmp_path):
    clock = HostClock(START, START)
    pipe, view = Mock(), Mock()
    pipe.wait_for_frames.side_effect = [fake_frameset(i) for i in (0, 0, 1, 2, 3)]
    view.poll.side_effect = ["space", None, None, "s", "q"]
    source = tmp_path / "source.log"
    source.write_text("".join(fake_log(2)))
    _, events = read_log(source)

    def stub(root, interface, offset):
        with gzip.open(root / "can.log.gz", "wt") as f:
            f.writelines(fake_log(2))
        from contextlib import nullcontext

        bus = Mock(counters=LINK, target_ns=None)
        bus.snapshot.return_value = [e for e in events if not e.target]
        return nullcontext(bus)

    with (
        patch("lerobot.scripts.piper_record.PassiveLog", side_effect=stub),
        patch.object(
            HostClock,
            "now",
            side_effect=[
                clock,
                clock,
                clock,
                clock,
                HostClock(START + PERIOD, START + PERIOD),
                HostClock(START + 2 * PERIOD, START + 2 * PERIOD),
                HostClock(START + 2 * PERIOD, START + 2 * PERIOD),
            ],
        ),
    ):
        run(
            pipe,
            view,
            fixture_workspace(),
            CONFIG | {"interface": "can0"},
            tmp_path,
            TASK,
            2,
        )
    root = tmp_path / "task_007_synthetic/episode_000001"
    meta, _, rows = review(root)
    assert len(rows) == 2 and meta["outcome"] == "success"
    assert all(row["trainable"] for row in rows)
    assert meta["task_id"] == 7 and meta["task_name"] == "synthetic"
    assert meta["config"]["task"] == TASK.description
    assert all(row["task_id"] == 7 for row in rows)


def test_full_receiver_mock(tmp_path):
    link = {
        "ifindex": 1,
        "stats64": {
            "rx": {"packets": 1, "errors": 0, "dropped": 0},
            "tx": {"packets": 0},
        },
    }
    after = json.loads(json.dumps(link))
    after["stats64"]["rx"]["packets"] = 200
    process = Mock(
        stdout=io.StringIO("".join(fake_log(1))), stderr=io.StringIO(), returncode=0
    )
    process.poll.return_value = None
    with (
        patch("lerobot.scripts.piper_record._link", side_effect=[link, after]),
        patch(
            "lerobot.scripts.piper_record.subprocess.Popen", return_value=process
        ) as popen,
        patch.object(PassiveLog, "snapshot"),
        PassiveLog(tmp_path, "can0", 0) as bus,
    ):
        bus.thread.join(2)
    assert bus.counters["tx_delta"] == 0 and bus.failure is None
    assert popen.call_args.args[0][-4:] == ["candump", "-L", "-d", "can0"]
    assert len(bus.feedback) > 12 and bus.target_ns is not None
    assert (tmp_path / "can_arrival_ns.i64").stat().st_size == 8 * len(
        list(fake_log(1))
    )
