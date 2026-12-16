"""P02 observations at exposure time and independent, half-open P01 action intervals."""

from bisect import bisect_left
from dataclasses import dataclass

import numpy as np

from lerobot.common.piper import build_state
from lerobot.processor.piper_geometry.calibration import interpolate_pose, pose9
from lerobot.robots.piper.stream import Cycle

PERIOD = 100_000_000
MAX_FEEDBACK_GAP_NS = 10_000_000


def sample_feedback(
    feedback: list[Cycle], rgb_ns: int, depth_ns: int, tool: np.ndarray, tolerance_ms: float = 10
) -> dict:
    """No extrapolation. A bad group is a barrier, never skip it to find a better pair."""
    i = bisect_left(feedback, depth_ns, key=lambda x: x.ns)
    if not 0 < i < len(feedback):
        raise ValueError("feedback_unbracketed")
    a, b = feedback[i - 1 : i + 1]
    if a.reason or b.reason:
        raise ValueError("feedback_" + (a.reason or b.reason))
    gap = b.ns - a.ns
    if not 0 < gap <= MAX_FEEDBACK_GAP_NS:
        raise ValueError("feedback_gap")
    nearest = min((a.ns, b.ns), key=lambda t: abs(t - depth_ns))
    error = max(abs(rgb_ns - depth_ns), abs(nearest - depth_ns)) / 1e6
    if not 0 < tolerance_ms <= 10 or error > tolerance_ms:
        raise ValueError("sync_skew")
    fraction = (depth_ns - a.ns) / gap

    def blend(x, y):
        return x + fraction * (y - x)

    tcp = interpolate_pose(a.pose, b.pose, fraction) @ tool
    width = blend(a.width, b.width)
    raw = blend(a.raw_width, b.raw_width)
    state = build_state(blend(a.q, b.q), blend(a.dq, b.dq), pose9(tcp), width, blend(a.effort, b.effort))
    return {
        "state": state.tolist(),
        "feedback_ns": nearest,
        "feedback_before_ns": a.ns,
        "feedback_after_ns": b.ns,
        "sync_error_ms": error,
        "feedback_gap_ms": gap / 1e6,
        "feedback_width_raw_m": raw,
        "feedback_width_m": width,
        "feedback_corrected": bool(raw != width),
        "feedback_valid": True,
    }


@dataclass(frozen=True)
class HoldRule:
    """Only load a separately validated rule. A missing rule always disables holding."""

    evidence: str
    max_age_ms: float
    max_joint_range_deg: float
    max_speed_rad_s: float
    max_width_range_mm: float

    def __post_init__(self) -> None:
        values = (self.max_age_ms, self.max_joint_range_deg, self.max_speed_rad_s, self.max_width_range_mm)
        if (
            not isinstance(self.evidence, str)
            or not self.evidence.strip()
            or not np.isfinite(values).all()
            or min(values) < 0
            or self.max_age_ms <= 0
        ):
            raise ValueError("need a validated hold rule with finite limits and evidence")

    def check(self, feedback: list[Cycle], origin: int, start: int, end: int) -> str:
        if start - origin > self.max_age_ms * 1e6:
            return "hold_expired"
        lo = bisect_left(feedback, origin, key=lambda e: e.ns)
        hi = bisect_left(feedback, end, key=lambda e: e.ns)
        if lo == 0 or hi >= len(feedback):
            return "feedback_unbracketed"
        group = feedback[lo - 1 : hi + 1]
        if any(f.reason for f in group) or any(
            not 0 < b.ns - a.ns <= MAX_FEEDBACK_GAP_NS for a, b in zip(group, group[1:], strict=False)
        ):
            return "feedback_interrupted"
        # Include the feedback immediately before this slot and just after it.
        stable = feedback[bisect_left(feedback, start, key=lambda e: e.ns) - 1 : hi + 1]
        if (
            np.rad2deg(np.ptp([f.q for f in stable], axis=0)).max() > self.max_joint_range_deg
            or np.abs([f.dq for f in stable]).max() > self.max_speed_rad_s
            or np.ptp([f.width for f in stable]) * 1000 > self.max_width_range_mm
        ):
            return "moving"
        return ""


def align_actions(
    rows: list[dict], events: list[Cycle], max_delay_ms: float, rule: HoldRule | None = None
) -> list[dict]:
    """One continuous recording per call. No state is shared across episode boundaries."""
    if not 0 < max_delay_ms <= 100:
        raise ValueError("expected 0 < action delay <= 100 ms")
    targets = [e for e in events if e.target]
    feedback = [e for e in events if not e.target]
    if any(a.ns > b.ns for a, b in zip(events, events[1:], strict=False)):
        raise ValueError("regressing CAN timestamps")
    latest = None
    result = []
    for k, row in enumerate(rows):
        start = row["frame_timestamp_ns"]
        end = rows[k + 1]["frame_timestamp_ns"] if k + 1 < len(rows) else row["planned_ns"] + PERIOD
        if (
            row["frame_index"] != k
            or (k and row["planned_ns"] != rows[k - 1]["planned_ns"] + PERIOD)
            or end <= start
            or abs(start - row["planned_ns"]) > PERIOD // 2
        ):
            raise ValueError("invalid slot boundary or missing index")
        left = bisect_left(targets, start, key=lambda e: e.ns)
        right = bisect_left(targets, end, lo=left, key=lambda e: e.ns)
        window = targets[left:right]
        new = next((e for e in window if not e.reason), None)
        raw = new or next((e for e in window if e.q is not None), None)
        lag = (raw.ns - start) / 1e6 if raw else None
        reason = "" if new else (window[0].reason if window else "no_target")
        if new and lag > max_delay_ms:
            reason = "target_late"
        if not row.get("interval_complete", True):
            reason = "incomplete_interval"
        source = "unresolved"
        used = None
        repair_reason = None
        if not reason:
            source, used = "observed", new
        elif reason == "no_target" and row.get("observation_valid", True):
            if latest is None:
                repair_reason = "no_history"
            elif rule is None:
                repair_reason = "unverified_hold"
            elif latest.end_ns is not None and latest.end_ns >= start:
                repair_reason = "target_straddles_boundary"
            else:
                repair_reason = rule.check(feedback, latest.ns, start, end)
                if not repair_reason:
                    source, used = "held", latest
        # Preserve the original validity, signed value and source time even for repaired labels.
        result.append(
            {
                "action_raw": [*raw.q.tolist(), raw.raw_width] if raw else [float("nan")] * 7,
                "action_valid": not reason,
                "reason": reason,
                "action_timestamp_ns": raw.ns if raw else None,
                "action_delay_ms": lag,
                "action_source": source,
                "source_timestamp_ns": used.ns if used else None,
                "action_age_ms": (start - used.ns) / 1e6 if source == "held" else None,
                "repair_reason": repair_reason,
                "target_width_raw_m": used.raw_width if used else None,
                "target_width_m": used.width if used else None,
                "target_corrected": bool(used and used.raw_width < 0),
                "target_q": used.q.tolist() if used else None,
                "trainable": bool(used and row.get("observation_valid", True)),
            }
        )
        if window:
            # Never reuse a stale 10 Hz label. Retain the last high-rate goal in the interval.
            latest = window[-1] if not reason and not window[-1].reason else None
        if (
            not row.get("observation_valid", True)
            or reason == "incomplete_interval"
            or repair_reason in ("feedback_interrupted", "feedback_unbracketed", "moving", "hold_expired")
        ):
            latest = None
    return result
