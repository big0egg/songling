"""Offline PiPER execution archive round trips using the real spawn writer."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pyarrow.parquet as pq
import pytest
from lerobot.common.piper import ACTION_JOINT, ACTION_NAMES
from lerobot.processor.piper_geometry.observation import Observation
from lerobot.rollout.strategies.piper_recorder import PiperRecorder


def sample(index, *, sent=True):
    stamp = 10**15 + index * 100_000_000
    metrics = {"planned_ns": stamp, "rgb_ns": stamp + 5, "depth_ns": stamp + 1}
    if sent:
        metrics.update(
            sent_action=dict(
                zip(ACTION_NAMES[ACTION_JOINT], np.arange(7) / 100, strict=True)
            ),
            submitted_ids=[341, 342, 343, 345],
            sent_ns=stamp + 34000000,
            candidate=[42.0] * 7,
            actions=[[55.0] * 7] * 16,
        )
    rgb = np.full((480, 640, 3), [220, 33, 111], np.uint8)
    depth = np.arange(640 * 480, dtype=np.uint16).reshape(480, 640)
    cap = SimpleNamespace(snapshot=SimpleNamespace(rgb=rgb, depth=depth))
    return Observation(metrics, cap, np.arange(23, dtype=np.float32))


def test_episodes(tmp_path):
    base = tmp_path / "task_000_pick_place"
    rec = PiperRecorder(base, {"fps": 10}, capacity=2)
    try:
        rec.begin()
        first = sample(0)
        rec.capture(first, "running")
        first.capture.snapshot.rgb[:] = 0
        second = sample(1)
        rec.capture(second, "paused")
        # Force saturation independent of scheduler speed.
        available = rec.free
        rec.free = type(available)(maxlen=0)
        rec.capture(sample(2), "running")
        rec.free = available
        rec.end("success", 1)
        rec.begin()
        assert rec.name == "episode_000002"
        partial = sample(5)
        partial.metrics["submitted_ids"] = [341]
        partial.capture = None
        rec.capture(partial, "running")
        with pytest.raises(ValueError, match="duplicate"):
            rec.capture(partial, "running")
        rec.capture(sample(7, sent=False), "running")
        rec.end("fault", 0, lock_reason="P02 entered standby during stop")
    finally:
        rec.close()
    root = base / "episode_000001"
    assert {p.name for p in root.iterdir()} == {
        "metadata.json",
        "frames.parquet",
        "rgb",
        "depth",
    }
    info = json.loads((root / "metadata.json").read_text())
    assert "motion_lock_reason" not in info
    assert (
        info["outcome"],
        info["pause_count"],
        info["frame_count"],
        info["dropped_images"],
    ) == ("success", 1, 3, 1)
    rows = pq.read_table(root / "frames.parquet").to_pylist()
    assert rows[0]["action"] == pytest.approx(np.arange(7) / 100)
    assert (
        rows[0]["state"] == list(range(23))
        and rows[0]["state_ns"] == rows[0]["depth_ns"]
    )
    assert "actions" not in rows[0] and "candidate" not in rows[0]
    assert (
        rows[1]["phase"] == "paused"
        and rows[1]["action"] is None
        and rows[1]["action_ns"] is None
    )
    assert (
        rows[2]["action_valid"]
        and not rows[2]["image_valid"]
        and rows[2]["error"] == "image_queue_full"
    )
    rgb = cv2.imread(str(root / "rgb/000000.png"))[:, :, ::-1]
    depth = cv2.imread(str(root / "depth/000000.png"), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(rgb, second.capture.snapshot.rgb) and np.array_equal(
        depth, second.capture.snapshot.depth
    )
    assert depth.dtype == np.uint16
    root = base / "episode_000002"
    info = json.loads((root / "metadata.json").read_text())
    assert info["missing_slots"] == 1
    assert info["motion_lock_reason"] == "P02 entered standby during stop"
    rows = pq.read_table(root / "frames.parquet").to_pylist()
    assert all(r["action"] is None for r in rows)
    assert not rows[0]["image_valid"] and rows[1]["frame_index"] == 1


def test_unwritable_destination_is_reported_before_start(tmp_path):
    f = tmp_path / "existing"
    f.write_text("unchanged")
    rec = PiperRecorder(f, {"fps": 10}, 1)
    with pytest.raises(RuntimeError):
        rec.begin()
    with pytest.raises(RuntimeError):
        rec.close()
    assert f.read_text() == "unchanged" and not rec.process.is_alive()
