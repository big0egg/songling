"""Bounded per-episode raw writer. No action wait or action imputation on the capture path."""

import json
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from queue import Full, Queue
from time import perf_counter_ns

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.cameras.realsense.rgbd_stream import Capture
from lerobot.processor.piper_geometry.calibration import Workspace
from lerobot.robots.piper.stream import Cycle, read_log

from .quality import summarize
from .synchronizer import PERIOD, align_actions, sample_feedback
from .tasks import PiperTask


def save_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, allow_nan=False, ensure_ascii=False)


def write_table(path: Path, rows: list[dict]) -> None:
    # Table.from_pylist would infer columns from the first record only (possibly a dropped slot).
    keys = sorted(set().union(*(r.keys() for r in rows)))
    table = pa.table({k: [r.get(k) for r in rows] for k in keys})
    with path.open("xb") as sink:
        pq.write_table(table, sink, compression="zstd")


def check_geometry(xyz: np.ndarray, vectors: np.ndarray, state: np.ndarray, num_points: int) -> None:
    if (
        xyz.shape != (num_points, 3)
        or vectors.shape != (num_points, 4)
        or not np.isfinite(xyz).all()
        or not np.isfinite(vectors).all()
        or (vectors[:, 3] < 0).any()
        or np.max(np.abs(xyz - vectors[:, :3] - state[12:15])) >= 1e-5
        or np.max(np.abs(np.linalg.norm(vectors[:, :3], axis=1) - vectors[:, 3])) >= 1e-5
    ):
        raise ValueError("inconsistent point geometry")


@dataclass(frozen=True)
class RecordingPreview:
    """A single completed slot. The UI treats the writer's arrays as read-only."""

    row: dict
    capture: Capture | None
    xyz: np.ndarray | None = None
    vectors: np.ndarray | None = None


class RawEpisode:
    @classmethod
    def start(
        cls, base: Path, workspace: Workspace, config: dict, clock_offset_ns: int, task: PiperTask
    ) -> "RawEpisode":
        directory = base / task.directory
        if workspace.profile["status"] == "diagnostic":
            directory /= "diagnostic"
        numbers = (p.name.removeprefix("episode_") for p in directory.glob("episode_*"))
        number = max((int(n) for n in numbers if n.isdecimal()), default=0) + 1
        # The constructor creates the directory exclusively, including after a restart.
        return cls(directory / f"episode_{number:06d}", workspace, config, clock_offset_ns, task)

    def __init__(self, root: Path, workspace: Workspace, config: dict, clock_offset_ns: int, task: PiperTask):
        if (
            config["fps"] != 10
            or not 1 <= config["queue_capacity"] <= 128
            or not 0 < config["max_sync_ms"] <= 10
            or not 0 < config["max_action_delay_ms"] <= 100
        ):
            raise ValueError("invalid recorder settings")
        root.mkdir(parents=True, exist_ok=False)
        self.root, self.workspace, self.config = root, workspace, config | {"task": task.description}
        for folder in ("rgb", "depth", "point_cloud", "vector_distance"):
            (root / folder).mkdir()
        save_json(root / "calibration.json", workspace.profile)
        self.meta = {
            "schema": "piper-raw-v3",
            "episode_id": root.name,
            "task_id": task.task_id,
            "task_name": task.name,
            "config": self.config,
            "calibration_id": workspace.profile["calibration_id"],
            "offset_ns": clock_offset_ns,
            "clock": "monotonic_ns = source_wall_ns + offset_ns",
            "width_rule": "[-1,0] mm -> 0",
        }
        save_json(root / "recording.json", self.meta)
        self.rows = []
        self.queue = Queue(maxsize=config["queue_capacity"])
        self._preview_lock = threading.Lock()
        self.latest_preview: RecordingPreview | None = None
        self.invalid_observations = 0
        self.failure = None
        self.closed = False
        self.journal = (root / "journal.jsonl").open("x", buffering=1)
        self.journal_lock = threading.Lock()
        self.worker = threading.Thread(target=self._worker, name="piper-raw")
        self.worker.start()

    def _journal(self, row: dict) -> None:
        with self.journal_lock:
            self.journal.write(json.dumps(row, allow_nan=False) + "\n")

    def _publish(self, preview: RecordingPreview) -> None:
        # Missing/overflow slots can arrive on the capture thread before an
        # older write completes. Never rewind the preview or queue images for Tk.
        with self._preview_lock:
            if not preview.row["observation_valid"]:
                self.invalid_observations += 1
            last = self.latest_preview
            if last is None or preview.row["frame_index"] > last.row["frame_index"]:
                self.latest_preview = preview

    def submit(self, planned_ns: int, capture: Capture | None, feedback: list[Cycle]) -> None:
        if self.closed or self.failure:
            raise RuntimeError("writer closed or failed") from self.failure
        if self.rows and planned_ns != self.rows[-1]["planned_ns"] + PERIOD:
            raise ValueError("expected one submission for every slot")
        row = {
            "episode_id": self.root.name,
            "task_id": self.meta["task_id"],
            "frame_index": len(self.rows),
            "planned_ns": planned_ns,
            "frame_timestamp_ns": planned_ns,
            "observation_valid": False,
            "feedback_valid": False,
            "pointcloud_valid": False,
            "observation_error": "missing_frameset",
            "queue_size": self.queue.qsize(),
        }
        self.rows.append(row)
        if capture is None:
            self._journal(row)
            self._publish(RecordingPreview(row, None))
            return
        snap = capture.snapshot
        if (
            snap.rgb.dtype != np.uint8
            or snap.rgb.shape != (480, 640, 3)
            or snap.depth.dtype != np.uint16
            or snap.depth.shape != (480, 640)
        ):
            raise ValueError("invalid raw RGB/Z16 arrays")
        row.update(
            capture.metadata,
            rgb_ns=snap.rgb_ns,
            frame_timestamp_ns=snap.depth_ns,
            observation_error="pending",
        )
        self._journal(row)
        try:
            self.queue.put_nowait((row, capture, feedback))
        except Full:
            row["observation_error"] = "queue_full"
            self._journal(row)
            self._publish(RecordingPreview(row, capture))

    def _store(self, row: dict, capture: Capture, feedback: list[Cycle]) -> None:
        start = perf_counter_ns()
        snap = capture.snapshot
        name = f"{row['frame_index']:06d}"
        for folder, image in (("rgb", cv2.cvtColor(snap.rgb, cv2.COLOR_RGB2BGR)), ("depth", snap.depth)):
            if not cv2.imwrite(
                str(self.root / folder / f"{name}.png"), image, [cv2.IMWRITE_PNG_COMPRESSION, 1]
            ):
                raise OSError("PNG write failed")
        try:
            row.update(
                sample_feedback(
                    feedback, snap.rgb_ns, snap.depth_ns, self.workspace.tool, self.config["max_sync_ms"]
                )
            )
            state = np.asarray(row["state"], dtype=np.float32)
            xyz, vectors = self.workspace.geometry(snap.depth, state[12:15], row)
            check_geometry(xyz, vectors, state, self.workspace.geometry.num_points)
        except ValueError as exc:
            row["observation_error"] = str(exc)
            self._publish(RecordingPreview(row, capture))
            return
        for folder, points in (("point_cloud", xyz), ("vector_distance", vectors)):
            with (self.root / folder / f"{name}.npy").open("xb") as f:
                np.save(f, points, allow_pickle=False)
        row.update(
            observation_valid=True,
            observation_error="",
            pointcloud_valid=True,
            write_ms=(perf_counter_ns() - start) / 1e6,
        )
        self._publish(RecordingPreview(row, capture, xyz, vectors))

    def _worker(self) -> None:
        while True:
            item = self.queue.get()
            try:
                if item is None:
                    return
                row, capture, feedback = item
                if self.failure:
                    row["observation_error"] = "writer_aborted"
                else:
                    self._store(row, capture, feedback)
                self._journal(row)
            except Exception as exc:
                row.update(observation_error="write_failed", observation_valid=False)
                self.failure = exc
            finally:
                self.queue.task_done()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.queue.put(None)
            self.worker.join()
            self.journal.close()
        if self.failure:
            raise OSError("raw episode write failed") from self.failure

    def abort(self, reason: str) -> None:
        try:
            self.close()
        finally:
            save_json(
                self.root / "aborted.json",
                {
                    "error": reason,
                    "slots": len(self.rows),
                    "failed_indices": [r["frame_index"] for r in self.rows if not r["observation_valid"]],
                },
            )

    def finish(self, outcome: str, counters: dict, note: str = "") -> dict:
        self.close()
        if (
            not self.rows
            or outcome not in ("success", "failed", "retry", "interrupted")
            or counters["tx_delta"] != 0
            or counters["rx_dropped"]
            or counters["rx_errors"]
        ):
            raise ValueError("empty episode or invalid link/episode status")
        decoder, events = read_log(self.root / "can.log.gz", self.meta["offset_ns"])
        for i, r in enumerate(self.rows):
            end = (
                self.rows[i + 1]["frame_timestamp_ns"] if i + 1 < len(self.rows) else r["planned_ns"] + PERIOD
            )
            r["interval_complete"] = bool(
                decoder.first_ns <= r["frame_timestamp_ns"] and decoder.last_ns >= end
            )
        labels = align_actions(self.rows, events, self.config["max_action_delay_ms"])
        rows = [row | label for row, label in zip(self.rows, labels, strict=True)]
        if outcome != "success" or self.workspace.profile["status"] == "diagnostic":
            for row in rows:
                row["trainable"] = False
        write_table(self.root / "frames.parquet", rows)
        report = summarize(rows)
        report["bytes"] = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())
        report["estimated_bytes_per_hour"] = round(report["bytes"] * 36000 / len(rows))
        report["estimated_hours_free"] = (
            shutil.disk_usage(self.root).free / report["estimated_bytes_per_hour"]
        )
        save_json(self.root / "quality.json", report)
        # A directory without this final marker is never eligible for export.
        save_json(
            self.root / "metadata.json",
            self.meta | {"outcome": outcome, "note": note, "link": counters, "slots": len(rows)},
        )
        return report
