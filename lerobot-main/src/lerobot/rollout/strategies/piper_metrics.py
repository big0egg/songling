"""Shadow run metadata, per-slot telemetry and host-monotonic latency distributions."""

import json
import logging
import time
from collections import Counter, deque
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from lerobot.common.piper import ACTION_EE
from lerobot.datasets.piper.quality import stats

logger = logging.getLogger(__name__)
METRICS = (
    "camera_ms",
    "prepare_ms",
    "queue_ms",
    "sync_ms",
    "geometry_ms",
    "network_ms",
    "engine_ms",
    "check_ms",
    "total_ms",
)


def summarize(rows: list[dict], overwritten: int) -> dict:
    counts = Counter(r["status"] for r in rows)
    measured = [r for r in rows if r["status"] in ("valid", "expired")]
    refills = [
        r
        for r in rows
        if r.get("refill", r["status"] in ("valid", "expired") and r.get("action_index", 0) == 0)
    ]
    refill_total = stats([r.get("refill_ms", r["total_ms"]) for r in refills])
    latency = {key: stats([r[key] for r in measured if r[key] is not None]) for key in METRICS}
    ik_times = [r["ik_ms"] for r in rows if "ik_ms" in r]
    if ik_times:
        latency["ik_ms"] = stats(ik_times)
    # Waiting between /start commands is neither a dropped frame nor inference time.
    intervals = [
        b["planned_ns"] - a["planned_ns"] for a, b in pairwise(rows) if a.get("segment") == b.get("segment")
    ]
    gaps = sum(max(0, delta // 100_000_000 - 1) for delta in intervals)
    seconds = sum(intervals) / 1e9
    active_s = seconds + (len(rows) - len(intervals)) / 10
    ready = [
        b["ready_ns"] - a["ready_ns"] for a, b in pairwise(measured) if a.get("segment") == b.get("segment")
    ]
    hz = len(ready) * 1e9 / sum(ready) if sum(ready) > 0 else 0
    return {
        "slots": len(rows) + gaps,
        "status": dict(counts),
        "invalid_reasons": dict(Counter(r["error"] for r in rows if r.get("error"))),
        "missing_slots": gaps,
        "overwritten": overwritten,
        "measured": len(measured),
        "geometry_backends": dict(Counter(r.get("geometry_backend", "cpu") for r in measured)),
        "span_s": seconds,
        "slot_hz": hz,
        "network_calls": len(refills),
        "queue_exhaustions": counts["starved"],
        "expired_slots": counts["expired"] + counts["expired_chunk"],
        "trimmed_steps": stats([r["trimmed_steps"] for r in refills if r.get("trimmed_steps") is not None]),
        "prediction_hz": len(refills) / active_s if active_s else 0,
        "on_time_hz": counts["valid"] / active_s if active_s else 0,
        "refill_total_ms": refill_total,
        "latency_ms": latency,
        "p95_under_100ms": bool(refills and refill_total["p95"] < 100),
    }


def _save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


class ShadowLog:
    def __init__(
        self,
        robot,
        cfg,
        *,
        cuda_graphs: bool,
        compact: bool = False,
        sa_centers: tuple[int, int] | None = None,
    ):
        self.root = robot.root
        self.started = None
        self.segment = 0
        self.count = 0
        self.overwritten = 0
        self.on_row = None
        self.stream = None
        self.ik_stream = None
        self.refill_samples = deque(maxlen=100)
        if compact:
            # Keep E10 diagnostics separate from the four physical replay streams.
            if cfg.policy.action_key == ACTION_EE:
                self.ik_stream = (self.root / "ik.jsonl").open("x", buffering=1)
            return
        _save(
            self.root / "metadata.json",
            {
                "checkpoint": str(cfg.policy.pretrained_path),
                "calibration_id": robot.workspace.profile["calibration_id"],
                "task_id": cfg.strategy.task_id,
                "interface": cfg.robot.interface,
                "device": torch.cuda.get_device_name(),
                "torch": str(torch.__version__),
                "visualize": cfg.strategy.visualize,
                "use_cudnn": cfg.strategy.use_cudnn,
                "gpu_geometry": robot.gpu_geometry is not None,
                "cuda_graphs": cuda_graphs,
                "fps": cfg.fps,
                "warmup": cfg.strategy.warmup,
                "policy": cfg.policy.type,
                "n_obs_steps": cfg.policy.n_obs_steps,
                "inference": {"type": cfg.inference.type, **asdict(cfg.inference)},
                "action_key": cfg.policy.action_key,
                "ablation": cfg.policy.ablation,
                "sa_centers": sa_centers,
                "tf32": cfg.tf32,
                "dispatch": not cfg.strategy.prediction_only,
                "speed_percent": getattr(cfg.robot, "speed_percent", None),
                "gripper_effort": getattr(cfg.robot, "gripper_effort", None),
                "interactive": cfg.interactive,
                "sdk_limits": robot.sdk_limits.metadata,
                "single_arm": cfg.robot.single_arm,
            },
        )
        self.stream = (self.root / "predictions.jsonl").open("x", buffering=1)

    def begin(self, robot) -> None:
        self.segment += 1
        self.count = 0
        self.started = time.monotonic()
        self.refills = 0
        self.expired = 0
        self.exhaustions = 0
        self.refill_samples = deque(maxlen=100)
        self._overwrite_start = robot.overwritten

    def end(self, robot) -> None:
        self.overwritten += robot.overwritten - self._overwrite_start

    @property
    def fps(self) -> float:
        return self.count / max(0.1, time.monotonic() - self.started)

    def write(self, row: dict) -> None:
        row["segment"] = self.segment
        if row.get("refill"):
            self.refills += 1
            self.refill_samples.append(row.get("refill_ms", row["total_ms"]))
        self.expired += row["status"] in ("expired", "expired_chunk")
        self.exhaustions += row["status"] == "starved"
        row.update(
            prediction_hz=self.refills / max(0.1, time.monotonic() - self.started),
            expired_slots=self.expired,
            queue_exhaustions=self.exhaustions,
            recent_refill_ms=stats(list(self.refill_samples)) or None,
        )
        if self.on_row is not None:
            self.on_row(row)
        if self.stream is not None:
            self.stream.write(json.dumps(row, allow_nan=False) + "\n")
        if self.ik_stream is not None and "candidate" in row:
            keys = (
                "segment",
                "planned_ns",
                "depth_ns",
                "action_index",
                "status",
                "candidate",
                "candidate_j7",
                "limited_action",
                "sent_action",
                "sent_ns",
                "submitted_ids",
                "ik_ms",
                "ik_mm",
                "ik_deg",
                "ik_delta_deg",
                "total_ms",
                "dispatch_error",
            )
            record = {k: row.get(k) for k in keys}
            self.ik_stream.write(json.dumps(record, allow_nan=False) + "\n")
        self.count += int(row["status"] in ("valid", "expired"))

    def finish(self, robot) -> None:
        if self.ik_stream is not None:
            self.ik_stream.close()
        if self.stream is None:
            return
        self.stream.close()
        with (self.root / "predictions.jsonl").open() as f:
            rows = [json.loads(line) for line in f]
        report = summarize(rows, self.overwritten)
        report["segments"] = self.segment
        report["submitted_targets"] = sum("sent_action" in row for row in rows)
        report["dispatch_errors"] = sum("dispatch_error" in row for row in rows)
        report.update(link=robot.bus.counters, peak_vram_mib=torch.cuda.max_memory_allocated() / 2**20)
        _save(self.root / "summary.json", report)
        _save(self.root / "latency.json", report["latency_ms"])
        logger.info(
            "PiPER %s | network %.2f Hz | %s | refill ms %s | CAN TX delta %s",
            self.root,
            report["prediction_hz"],
            report["status"],
            report["refill_total_ms"],
            (report["link"] or {}).get("tx_delta", "unverified"),
        )
        if rows:
            keys = sorted(set().union(*(r.keys() for r in rows)))
            pq.write_table(
                pa.table({k: [r.get(k) for r in rows] for k in keys}), self.root / "predictions.parquet"
            )
        if report["measured"]:
            _plot(self.root, [r for r in rows if r["status"] in ("valid", "expired")])


def _plot(root: Path, rows: list[dict]) -> None:
    """Small summary plots using the same OpenCV dependency as the camera."""
    import cv2

    t = np.array([(r["planned_ns"] - rows[0]["planned_ns"]) / 1e9 for r in rows])
    breaks = np.flatnonzero(np.diff([r.get("segment", 1) for r in rows])) + 1
    x = (84 + 980 * t / max(0.1, t[-1])).astype(int)
    palette = [(255, 178, 95), (100, 227, 163), (215, 141, 233), (44, 199, 255), (91, 93, 241)]

    def plot(canvas, top, height, series, limits):
        low, high = limits

        def label(text, xx, yy, color=(220, 218, 211)):
            cv2.putText(canvas, text, (int(xx), yy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

        for k in range(5):
            y = top + height * k // 4
            cv2.line(canvas, (84, y), (1064, y), (63, 48, 35))
            label(f"{high - k * (high - low) / 4:.2f}", 8, y + 5)
        for k in range(6):
            label(f"{t[-1] * k / 5:.1f}s", 75 + 196 * k, top + height + 24)
        for i, (name, values) in enumerate(series.items()):
            label(name, 84 + i * 197, top - 15, palette[i])
            y = top + height * (high - np.asarray(values)) / (high - low)
            for part in np.split(np.column_stack((x, y)), breaks):
                points = part[np.isfinite(part[:, 1])].astype(np.int32)
                if len(points):
                    cv2.polylines(canvas, [points], False, palette[i], 2, cv2.LINE_AA)
                    cv2.circle(canvas, tuple(points[-1]), 2, palette[i], -1)

    latency = np.full((450, 1120, 3), (39, 26, 16), dtype=np.uint8)
    series = {
        key: [float(r[key]) if r[key] is not None else np.nan for r in rows]
        for key in ("total_ms", "geometry_ms", "network_ms", "camera_ms")
    }
    series["deadline_ms"] = [100] * len(rows)
    plot(latency, 58, 342, series, (0, 1.05 * max(100, max(series["total_ms"]))))
    trajectory = np.full((780, 1120, 3), (39, 26, 16), dtype=np.uint8)
    for i, axis in enumerate("XYZ"):
        a = [r["state"][12 + i] for r in rows]
        b = [r["tcp"][r.get("action_index", 0)][i] for r in rows]
        plot(
            trajectory,
            50 + 260 * i,
            170,
            {f"TCP {axis} (m)": a, f"Predicted {axis} (m)": b},
            (min(a + b) - 0.02, max(a + b) + 0.02),
        )
    for name, canvas in (("latency", latency), ("trajectory", trajectory)):
        if not cv2.imwrite(str(root / f"{name}.png"), canvas):
            raise OSError(f"could not save {name}.png")
