"""PiPER V3 diagnostics from a single candump -L stream. No robot interface or bus object."""

from collections import Counter
from math import isfinite
from typing import TYPE_CHECKING, TextIO

import numpy as np

from lerobot.common.piper import MIN_WIDTH_M, build_state, correct_width
from lerobot.utils.import_utils import _can_available, require_package

if TYPE_CHECKING or _can_available:
    from can import CanutilsLogReader, Message

# Require a fresh status frame per observed 200 Hz cycle. Never fill a hole with old SDK values.
_FEEDBACK = (*range(0x2A1, 0x2A9), *range(0x251, 0x257))
_TARGET = (0x155, 0x156, 0x157, 0x159)


class _Cycle:
    def __init__(self, ids: tuple[int, ...]) -> None:
        self.ids = ids
        self.parts: dict[int, Message] = {}
        self.rejected = 0

    def add(self, frame: "Message") -> bool:
        key = frame.arbitration_id
        if key == self.ids[0]:
            self.rejected += bool(self.parts)
            self.parts.clear()
        elif not self.parts:
            return False
        if key in self.parts or len(frame.data) != 8 or frame.dlc != 8:
            self.parts.clear()
            self.rejected += 1
            return False
        self.parts[key] = frame
        # Observed feedback bursts span <2.5 ms, with cycles about 5 ms apart.
        if frame.timestamp - self.parts[self.ids[0]].timestamp >= 0.003:
            self.parts.clear()
            self.rejected += 1
            return False
        return len(self.parts) == len(self.ids)


def _pose(pose: np.ndarray) -> np.ndarray:
    """Controller XYZ in mm and fixed-axis XYZ angles in degrees, without TCP calibration."""
    x, y, z = np.deg2rad(pose[3:])
    sx, sy, sz = np.sin((x, y, z))
    cx, cy, cz = np.cos((x, y, z))
    return np.array(
        [*(pose[:3] / 1000), cz * cy, sz * cy, -sy, cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx]
    )


def _summary(values: list[float]) -> dict:
    if not values:
        return {}
    return dict(
        zip(
            ("min", "p50", "p95", "max"),
            np.percentile(values, [0, 50, 95, 100]).round(6).tolist(),
            strict=True,
        )
    )


def analyze_log(stream: TextIO) -> dict:
    """Check raw fields and numeric constraints only. Never emit training data."""
    require_package("python-can", "can-dep", "can")
    try:
        from piper_sdk import C_PiperForwardKinematics, C_PiperParserV3, PiperMessage_V3
    except ImportError as exc:
        raise ImportError("Install environments/requirements-v02.txt for SDK V3 replay") from exc

    parser = C_PiperParserV3()
    msg = PiperMessage_V3()
    feedback, target = _Cycle(_FEEDBACK), _Cycle(_TARGET)
    counts, status, rejects, modes = Counter(), Counter(), Counter(), Counter()
    times, spans, widths, efforts, speeds = [], [], [], [], []
    first, first_target = {}, {}
    targets = invalid_targets = 0
    corrected_targets = corrected_feedback = 0
    start = last = None
    channel = None
    for frame in CanutilsLogReader(stream):
        t, key = frame.timestamp, frame.arbitration_id
        if not isfinite(t) or (last is not None and t < last):
            raise ValueError("invalid or decreasing CAN timestamp")
        if start is None:
            start, channel = t, frame.channel
        if (
            frame.channel != channel
            or not frame.is_rx
            or frame.is_extended_id
            or frame.is_remote_frame
            or frame.is_error_frame
            or frame.is_fd
        ):
            raise ValueError("expected one channel of standard CAN RX data frames")
        last = t
        counts[key] += 1
        if key not in _FEEDBACK and key not in _TARGET:
            continue
        cycle = feedback if key in _FEEDBACK else target
        if not cycle.add(frame):
            continue
        for part in cycle.parts.values():
            if not parser.DecodeMessage(part, msg):
                raise ValueError(f"V3 decoder rejected 0x{part.arbitration_id:X}")
        first_part = cycle.parts[cycle.ids[0]]
        cycle.parts.clear()
        if cycle is target:
            grip = msg.arm_gripper_ctrl_v3
            # Only an enabled width command without clear-error or zero-setting flags.
            raw_width = grip.grippers_val / 1_000_000
            if grip.status_code != 1 or grip.set_zero != 0 or raw_width < MIN_WIDTH_M:
                invalid_targets += 1
                continue
            targets += 1
            corrected_targets += int(raw_width < 0)
            if not first_target:
                first_target = {
                    "q_rad": np.deg2rad(
                        [getattr(msg.arm_joint_ctrl, f"joint_{i}") / 1000 for i in range(1, 7)]
                    ).tolist(),
                    "raw_width_m": raw_width,
                    "width_m": correct_width(raw_width),
                }
            continue

        times.append(first_part.timestamp)
        spans.append((t - first_part.timestamp) * 1000)
        status[first_part.data.hex()] += 1
        q = np.deg2rad([getattr(msg.arm_joint_feedback, f"joint_{i}") / 1000 for i in range(1, 7)])
        speed = [getattr(msg, f"arm_high_spd_feedback_{i}").motor_speed / 1000 for i in range(1, 7)]
        speeds.append(speed)
        pose = (
            np.array(
                [getattr(msg.arm_end_pose, f"{axis}_axis") for axis in ("X", "Y", "Z", "RX", "RY", "RZ")]
            )
            / 1000
        )
        if not first:
            first = {"q_rad": q.tolist(), "controller_pose_mm_deg": pose.tolist()}
            for offset in (0, 1):
                fk = C_PiperForwardKinematics(dh_is_offset=offset).CalFK(q.tolist())[-1]
                first[f"fk_offset_{offset}_xyz_error_mm"] = float(np.linalg.norm(pose[:3] - fk[:3]))
        measured = msg.gripper_feedback_v3
        efforts.append(measured.grippers_effort / 1000)
        modes[int(measured.mode)] += 1
        if int(measured.mode) != 0:
            rejects["gripper feedback is not width"] += 1
            continue
        widths.append(measured.grippers_val / 1000)
        try:
            # This only exercises the numeric S4 checks. Speed and tool transforms are uncalibrated.
            build_state(q, speed, _pose(pose), measured.grippers_val / 1_000_000, efforts[-1])
            corrected_feedback += int(measured.grippers_val < 0)
        except ValueError as exc:
            rejects[str(exc)] += 1

    if start is None or last is None:
        raise ValueError("empty CAN log")
    dt = np.diff(times)
    return {
        "channel": channel,
        "elapsed_s": round(last - start, 6),
        "frames": counts.total(),
        "id_counts": {f"0x{k:03X}": counts[k] for k in sorted(counts)},
        "target_id_counts": {
            f"0x{k + offset:03X}": counts[k + offset] for offset in (0, 16, 32) for k in (0x151, *_TARGET)
        },
        "feedback_groups": len(times),
        "feedback_hz": round(1 / float(dt.mean()), 3) if len(dt) and dt.mean() > 0 else None,
        "feedback_incomplete": feedback.rejected + bool(feedback.parts),
        "feedback_interval_ms": _summary((dt * 1000).tolist()),
        "feedback_span_ms": _summary(spans),
        "status_hex_counts": dict(status),
        "first_feedback": first,
        "motor_speed_min_rad_s": np.min(speeds, axis=0).tolist() if speeds else [],
        "motor_speed_max_rad_s": np.max(speeds, axis=0).tolist() if speeds else [],
        "gripper_mode_counts": dict(modes),
        "width_mm": _summary(widths),
        "feedback_width_corrections": corrected_feedback,
        "target_width_corrections": corrected_targets,
        "effort_Nm": _summary(efforts),
        "s4_numeric_rejections": dict(rejects),
        "s4_numeric_passes": len(times) - rejects.total(),
        "standard_target_candidates": targets,
        "first_target": first_target,
        "target_incomplete": target.rejected + bool(target.parts),
        "target_gripper_rejections": invalid_targets,
    }
