"""Four-stream execution archive. Only the spawned writer owns the files and PNG encoder."""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from collections import deque
from pathlib import Path
from queue import Empty, Full
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.common.piper import ACTION_JOINT, ACTION_NAMES, STATE_NAMES

if TYPE_CHECKING:
    from lerobot.processor.piper_geometry.observation import Observation

_KEYS = ACTION_NAMES[ACTION_JOINT]
_PIXELS = 480 * 640
_SCHEMA = pa.schema(
    [
        ("frame_index", pa.int64()),
        ("planned_ns", pa.int64()),
        ("rgb_ns", pa.int64()),
        ("depth_ns", pa.int64()),
        ("state_ns", pa.int64()),
        ("action_ns", pa.int64()),
        ("phase", pa.string()),
        ("state", pa.list_(pa.float32())),
        ("action", pa.list_(pa.float32())),
        ("action_valid", pa.bool_()),
        ("image_valid", pa.bool_()),
        ("error", pa.string()),
    ]
)


def _images(buffer: Any, slot: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.frombuffer(buffer, dtype=np.uint8, count=5 * _PIXELS, offset=slot * 5 * _PIXELS)
    return data[: 3 * _PIXELS].reshape(480, 640, 3), data[3 * _PIXELS :].view(np.uint16).reshape(480, 640)


def _metadata(root: Path, info: dict) -> None:
    temp = root / "metadata.tmp"
    temp.write_text(json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(root / "metadata.json")


def _allocate(base: Path) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    last = max((int(p.name[8:]) for p in base.glob("episode_*") if p.name[8:].isdigit()), default=0)
    while True:
        last += 1
        root = base / f"episode_{last:06d}"
        try:
            root.mkdir()
            return root
        except FileExistsError:
            continue


def _writer(base: Path, buffer: Any, messages: Any, replies: Any) -> None:
    import cv2

    cv2.setNumThreads(1)
    params = [cv2.IMWRITE_PNG_COMPRESSION, 1]
    parquet = root = None
    rows = []
    info = {}
    try:
        while True:
            kind, payload, slot = messages.get()
            if kind == "close":
                if parquet is not None:
                    raise RuntimeError("unfinalized PiPER episode")
                return
            if kind == "begin":
                if parquet is not None:
                    raise RuntimeError("episode already active")
                root = _allocate(base)
                info = payload | {"episode_id": root.name, "outcome": "incomplete"}
                _metadata(root, info)
                for folder in ("rgb", "depth"):
                    (root / folder).mkdir()
                parquet = pq.ParquetWriter(root / "frames.parquet.part", _SCHEMA)
                replies.put(("opened", root.name))
                continue
            if parquet is None or root is None:
                raise RuntimeError("writer has no active episode")
            if kind == "frame":
                if slot is not None:
                    rgb, depth = _images(buffer, slot)
                    name = f"{payload['frame_index']:06d}.png"
                    for folder, pixels in (("rgb", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)), ("depth", depth)):
                        if not cv2.imwrite(str(root / folder / name), pixels, params):
                            raise OSError(f"cannot write {folder}/{name}")
                    replies.put(("free", slot))
                rows.append(payload)
            if rows and (len(rows) >= 64 or kind == "end"):
                parquet.write_table(pa.Table.from_pylist(rows, schema=_SCHEMA))
                rows.clear()
            if kind == "end":
                parquet.close()
                parquet = None
                (root / "frames.parquet.part").replace(root / "frames.parquet")
                _metadata(root, info | payload)
                root = None
    except BaseException as exc:
        replies.put(("error", repr(exc)))
        if parquet is not None:
            parquet.close()
        if root is not None:
            _metadata(root, info | {"outcome": "fault", "writer_error": repr(exc)})
        raise


class PiperRecorder:
    """Single producer. Full image ring drops image pairs only, never shifts a timestamp."""

    def __init__(self, base: Path, metadata: dict, capacity: int = 16):
        if type(capacity) is not int or not 1 <= capacity <= 128:
            raise ValueError("invalid archive capacity")
        self.base = base
        self.metadata = metadata
        self.capacity = capacity
        self.free = deque(range(capacity))
        self.active = False
        self.name = ""
        self.count = self.dropped = self.missing = 0
        self.last_ns = None
        self.error = None
        self.closed = False
        ctx = mp.get_context("spawn")  # Never fork a process with CUDA, Tk or a CAN socket.
        self.buffer = ctx.RawArray("B", capacity * 5 * _PIXELS)
        self.messages = ctx.Queue(maxsize=1024)  # Small row descriptors; no image bytes in this queue.
        self.replies = ctx.Queue()
        self.process = ctx.Process(
            target=_writer,
            args=(base, self.buffer, self.messages, self.replies),
            name="piper-archive",
            daemon=True,
        )
        self.process.start()

    def _reply(self, kind: str, value: Any) -> None:
        if kind == "error":
            self.error = value
            raise RuntimeError(f"PiPER recording failed: {value}")
        if kind == "free":
            self.free.append(value)
        if kind == "opened":
            self.name = value

    def check(self) -> None:
        if self.error:
            raise RuntimeError(self.error)
        while True:
            try:
                self._reply(*self.replies.get_nowait())
            except Empty:
                break
        if not self.process.is_alive():
            raise RuntimeError(f"PiPER writer exited ({self.process.exitcode})")

    def _post(self, kind: str, payload: dict, slot: int | None = None) -> None:
        try:
            self.messages.put_nowait((kind, payload, slot))
        except Full as exc:
            raise RuntimeError("PiPER metadata queue exhausted") from exc

    def begin(self) -> None:
        if self.active:
            raise RuntimeError("episode already active")
        self.check()
        self.name = ""
        self.last_ns = None
        self.count = self.dropped = self.missing = 0
        self._post(
            "begin",
            self.metadata
            | {
                "started_ns": time.time_ns(),
                "state_names": STATE_NAMES,
                "action_names": _KEYS,
                "format": "piper-execution-v1",
                "image_size": [640, 480],
                "depth_format": "Z16",
            },
        )
        # No motion until the archive destination has actually opened.
        deadline = time.monotonic() + 20
        while not self.name:
            try:
                self._reply(*self.replies.get(timeout=0.1))
            except Empty:
                self.check()
                if time.monotonic() >= deadline:
                    raise TimeoutError("PiPER writer not ready") from None
        self.active = True

    def capture(self, obs: Observation, phase: str) -> None:
        if not self.active:
            raise RuntimeError("episode not started")
        self.check()
        m = obs.metrics
        planned = m["planned_ns"]
        if self.last_ns is not None:
            if planned <= self.last_ns:
                raise ValueError("duplicate or reordered PiPER observation")
            self.missing += max(0, round((planned - self.last_ns) * self.metadata["fps"] / 1e9) - 1)
        self.last_ns = planned
        state = obs.state if obs.state is not None else obs.aligned_state
        if state is not None and (state.shape != (23,) or not np.isfinite(state).all()):
            raise ValueError("invalid PiPER state")
        applied = m.get("sent_action")
        valid = (
            phase == "running"
            and applied is not None
            and m.get("sent_ns") is not None
            and m.get("submitted_ids") == [0x155, 0x156, 0x157, 0x159]
            and set(applied) == set(_KEYS)
        )
        action = [float(applied[k]) for k in _KEYS] if valid else None
        if action is not None and not np.isfinite(action).all():
            raise ValueError("invalid PiPER target")
        slot = None
        error = m.get("dispatch_error") or m.get("error")
        if obs.capture is not None and self.free:
            snapshot = obs.capture.snapshot
            if (
                snapshot.rgb.dtype != np.uint8
                or snapshot.depth.dtype != np.uint16
                or (snapshot.rgb.shape != (480, 640, 3) or snapshot.depth.shape != (480, 640))
            ):
                raise ValueError("expected 640 x 480 RGB and Z16")
            slot = self.free.popleft()
            rgb, depth = _images(self.buffer, slot)
            np.copyto(rgb, snapshot.rgb)
            np.copyto(depth, snapshot.depth)
        else:
            self.dropped += 1
            error = error or ("missing_capture" if obs.capture is None else "image_queue_full")
        self._post(
            "frame",
            {
                "frame_index": self.count,
                "planned_ns": planned,
                "rgb_ns": m.get("rgb_ns"),
                "depth_ns": m.get("depth_ns"),
                "state_ns": m.get("depth_ns") if state is not None else None,
                "action_ns": m["sent_ns"] if valid else None,
                "phase": phase,
                "state": state.tolist() if state is not None else None,
                "action": action,
                "action_valid": valid,
                "image_valid": slot is not None,
                "error": error,
            },
            slot,
        )
        self.count += 1

    def end(self, outcome: str, pauses: int, *, lock_reason: str = "") -> None:
        if not self.active or outcome not in {"success", "failure", "aborted", "fault"}:
            raise ValueError("invalid PiPER episode outcome")
        self._post(
            "end",
            {
                "outcome": outcome,
                **({"motion_lock_reason": lock_reason} if lock_reason else {}),
                "pause_count": pauses,
                "frame_count": self.count,
                "dropped_images": self.dropped,
                "missing_slots": self.missing,
                "ended_ns": time.time_ns(),
            },
        )
        self.active = False

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.check()
            if self.active:
                self.end("aborted", 0)
            self._post("close", {})
            deadline = time.monotonic() + 15
            while self.process.is_alive() and time.monotonic() < deadline:
                try:
                    self._reply(*self.replies.get(timeout=0.1))
                except Empty:
                    continue
            self.process.join(timeout=1)
            if self.process.exitcode != 0:
                raise RuntimeError(f"PiPER writer failed to close ({self.process.exitcode})")
        finally:
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
            for q in (self.messages, self.replies):
                q.cancel_join_thread()
                q.close()
