"""Receive-only PiPER V3 cycle decoder, shared by the recorder and offline replay."""

import gzip
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np

from lerobot.common.piper import MIN_WIDTH_M, correct_width

from .passive import _FEEDBACK, _TARGET, _Cycle, _pose


@dataclass(frozen=True, slots=True)
class Cycle:
    ns: int
    target: bool
    q: np.ndarray | None = None
    raw_width: float | None = None
    reason: str = ""
    dq: np.ndarray | None = None
    pose: np.ndarray | None = None
    effort: float | None = None
    end_ns: int | None = None

    @property
    def width(self) -> float:
        if self.reason or self.raw_width is None:
            raise ValueError(self.reason or "missing width")
        return correct_width(self.raw_width)


def _decode(msg, target: bool, ns: int, end_ns: int) -> Cycle:
    src = msg.arm_joint_ctrl if target else msg.arm_joint_feedback
    q = np.deg2rad([getattr(src, f"joint_{i}") / 1000 for i in range(1, 7)])
    gripper = msg.arm_gripper_ctrl_v3 if target else msg.gripper_feedback_v3
    width = gripper.grippers_val / 1_000_000
    reason = "width_below_tolerance" if width < MIN_WIDTH_M else ""
    if target:
        if gripper.status_code != 1 or gripper.set_zero != 0:
            reason = "invalid_target_mode"
        return Cycle(ns, True, q, width, reason, end_ns=end_ns)
    if int(gripper.mode) != 0:
        reason = "invalid_feedback_mode"
    speed = np.array([getattr(msg, f"arm_high_spd_feedback_{i}").motor_speed / 1000 for i in range(1, 7)])
    values = np.array([getattr(msg.arm_end_pose, f"{a}_axis") for a in ("X", "Y", "Z", "RX", "RY", "RZ")])
    return Cycle(
        ns, False, q, width, reason, speed, _pose(values / 1000), gripper.grippers_effort / 1000, end_ns
    )


class Decoder:
    """Keep no driver or bus object. The SDK parser is only given complete groups."""

    def __init__(self, offset_ns: int = 0, channel: str | None = None, *, stop_on_fault: bool = False):
        from piper_sdk import C_PiperParserV3, PiperMessage_V3

        self.parser, self.msg = C_PiperParserV3(), PiperMessage_V3()
        self.offset_ns = offset_ns
        self.channel = channel
        self.stop_on_fault = stop_on_fault
        self.first_ns = self.last_ns = None
        self.cycles = {_TARGET[0]: _Cycle(_TARGET), _FEEDBACK[0]: _Cycle(_FEEDBACK)}

    def _time(self, frame) -> int:
        # candump -L has microsecond precision. Round before converting to int64 nanoseconds.
        return round(frame.timestamp * 1_000_000) * 1000 + self.offset_ns

    def read(self, stream: TextIO) -> Iterator[Cycle]:
        from can import CanutilsLogReader

        for frame in CanutilsLogReader(stream):
            ns = self._time(frame)
            if self.first_ns is None:
                self.first_ns = ns
                if self.channel is None:
                    self.channel = frame.channel
            if (
                ns < 0
                or (self.last_ns is not None and ns < self.last_ns)
                or frame.channel != self.channel
                or not frame.is_rx
                or frame.is_extended_id
                or frame.is_remote_frame
                or frame.is_error_frame
                or frame.is_fd
            ):
                raise ValueError("unexpected channel/frame or regressing CAN clock")
            self.last_ns = ns
            key = frame.arbitration_id
            # Check each status immediately, even if its group never completes.
            if self.stop_on_fault and key == 0x2A1:
                if len(frame.data) != 8:
                    raise RuntimeError("malformed P02 status")
                status, error = frame.data[1], int.from_bytes(frame.data[6:8], "big")
                if status or error:
                    fault = "collision" if status == 7 else "arm fault"
                    raise RuntimeError(f"P02 {fault}: status={status:#04x}, error={error:#06x}")
            if key not in _FEEDBACK and key not in _TARGET:
                continue
            target = key in _TARGET
            start = _TARGET[0] if target else _FEEDBACK[0]
            group = self.cycles[start]
            if not group.parts and key != start:
                yield Cycle(ns, target, reason="orphan")
                continue
            prior = group.parts.get(start, frame)
            rejected = group.rejected
            complete = group.add(frame)
            if group.rejected != rejected:
                yield Cycle(self._time(prior), target, reason="incomplete", end_ns=ns)
            if not complete:
                continue
            stamp = self._time(group.parts[start if target else 0x2A2])
            for part in group.parts.values():
                if not self.parser.DecodeMessage(part, self.msg):
                    raise ValueError("PiPER V3 decoder rejected frame")
            group.parts.clear()
            yield _decode(self.msg, target, stamp, ns)
        for start, group in self.cycles.items():
            if group.parts:
                yield Cycle(self._time(group.parts[start]), start == _TARGET[0], reason="incomplete")
        if self.first_ns is None:
            raise ValueError("empty CAN stream")


def read_log(path: Path, offset_ns: int = 0) -> tuple[Decoder, list[Cycle]]:
    decoder = Decoder(offset_ns)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="ascii") as stream:
        return decoder, sorted(decoder.read(stream), key=lambda e: e.ns)
