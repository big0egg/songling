"""Small, JSON-safe summaries for recorded episodes and historical CAN-only replay."""

from collections import Counter

import numpy as np

from lerobot.robots.piper.stream import Cycle

from .synchronizer import PERIOD, align_actions


def stats(values: list) -> dict:
    if not values:
        return {}
    return dict(
        zip(("p50", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100]).tolist(), strict=True)
    )


def summarize(rows: list[dict]) -> dict:
    metrics = (
        "action_delay_ms",
        "action_age_ms",
        "feedback_gap_ms",
        "sync_error_ms",
        "geometry_ms",
        "project_ms",
        "crop_ms",
        "voxel_ms",
        "fps_ms",
        "vector_ms",
        "write_ms",
        "queue_size",
        "clock_drift_ns",
        "depth_points",
        "crop_points",
        "voxel_points",
    )
    return dict(
        slots=len(rows),
        observations=sum(r.get("observation_valid", False) for r in rows),
        target_corrections=sum(r["target_corrected"] for r in rows),
        feedback_corrections=sum(bool(r.get("feedback_corrected")) for r in rows),
        trainable=sum(r["trainable"] for r in rows),
        sources=dict(Counter(r["action_source"] for r in rows)),
        action_rejections=dict(Counter(r["reason"] for r in rows if r["reason"])),
        observation_rejections=dict(
            Counter(r["observation_error"] for r in rows if r.get("observation_error"))
        ),
        repair_reasons=dict(Counter(r["repair_reason"] for r in rows if r["repair_reason"])),
        **{k: stats([r[k] for r in rows if r.get(k) is not None]) for k in metrics},
    )


def can_report(events: list[Cycle], start_ns: int, end_ns: int, delay_ms: float = 100) -> dict:
    rows = [
        {"frame_index": i, "planned_ns": t, "frame_timestamp_ns": t, "observation_valid": False}
        for i, t in enumerate(range(start_ns, end_ns - PERIOD + 1, PERIOD))
    ]
    actions = align_actions(rows, events, delay_ms)
    # This replay has no camera. Even valid goals cannot create a training example.
    report = summarize(actions)
    for target, name in ((True, "target"), (False, "feedback")):
        groups = [e for e in events if e.target == target]
        complete = [e for e in groups if e.q is not None]
        intervals = np.diff([e.ns for e in complete]) / 1e6
        report[name] = {
            "complete": len(complete),
            "valid": sum(not e.reason for e in complete),
            "corrected": sum(e.raw_width < 0 and not e.reason for e in complete),
            "rejected": dict(Counter(e.reason for e in groups if e.reason)),
            "interval_ms": stats(intervals.tolist()),
            "gaps_over_100ms": int(sum(intervals > 100)),
        }
    report["scope"] = "CAN only, complete 100 ms slots from first message"
    return report
