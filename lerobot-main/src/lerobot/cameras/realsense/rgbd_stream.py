"""Native, unaligned RGB8/Z16 framesets with a measured host-to-monotonic offset."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .rgbd_snapshot import RGBDSnapshot


@dataclass(frozen=True)
class HostClock:
    wall_ns: int
    mono_ns: int

    @classmethod
    def now(cls) -> "HostClock":
        before = time.monotonic_ns()
        wall = time.time_ns()
        return cls(wall, (before + time.monotonic_ns()) // 2)

    @property
    def offset(self) -> int:
        return self.mono_ns - self.wall_ns


@dataclass(frozen=True)
class Capture:
    snapshot: RGBDSnapshot
    metadata: dict


class FrameSyncError(ValueError):
    """An RGB-D pair is missing or its timestamps cannot be used for synchronization."""


def frameset(frames: Any, clock: HostClock, received: HostClock, *, check_rgb_age: bool = False) -> Capture:
    color, depth = frames.get_color_frame(), frames.get_depth_frame()
    if not color or not depth:
        raise FrameSyncError("missing RGB-D pair")
    domain = str(color.get_frame_timestamp_domain()).split(".")[-1]
    if domain != "global_time" or depth.get_frame_timestamp_domain() != color.get_frame_timestamp_domain():
        raise FrameSyncError("D435i needs matching global_time timestamps")
    rgb_ns, depth_ns = (round(f.get_timestamp() * 1e6) for f in (color, depth))
    skew = received.offset - clock.offset
    depth_age = received.wall_ns - depth_ns
    rgb_age = received.wall_ns - rgb_ns
    ages = (depth_age, rgb_age) if check_rgb_age else (depth_age,)
    if abs(skew) > 2_000_000 or any(not -10_000_000 <= age <= 200_000_000 for age in ages):
        reason = "clock step" if abs(skew) > 2_000_000 else "RGB-D timestamp out of range"
        raise FrameSyncError(
            f"{reason}: depth_age_ms={depth_age / 1e6:.3f}, rgb_age_ms={rgb_age / 1e6:.3f}, "
            f"clock_drift_ms={skew / 1e6:.3f} (age -10..200 ms, clock drift +/-2 ms)"
        )
    rgb, z16 = (np.array(f.get_data(), copy=True) for f in (color, depth))
    if (
        rgb.dtype != np.uint8
        or z16.dtype != np.uint16
        or rgb.shape != (480, 640, 3)
        or z16.shape != (480, 640)
    ):
        raise ValueError("expected 640x480 RGB8+Z16")
    metadata = {
        "clock": domain,
        "color_frame": color.get_frame_number(),
        "depth_frame": depth.get_frame_number(),
        "color_source_ns": rgb_ns,
        "depth_source_ns": depth_ns,
        "received_ns": received.mono_ns,
        "received_wall_ns": received.wall_ns,
        "clock_drift_ns": skew,
    }
    return Capture(RGBDSnapshot(rgb_ns + clock.offset, depth_ns + clock.offset, rgb, z16), metadata)


def wait_for_fresh_rgbd(
    pipe: Any, *, recovery: bool = False, on_wait: Callable[[], None] | None = None
) -> tuple[HostClock, int, Capture]:
    """Wait for advancing 30 Hz pairs before sampling. Never resync an active recording."""
    # Let global_time settle for two seconds on startup, then check one full second.
    # A running preview only needs a short streak after a transient timing failure.
    skip, required, timeout_s = (0, 3, 3) if recovery else (60, 30, 10)
    clock = HostClock.now()
    deadline = clock.mono_ns + timeout_s * 1_000_000_000
    count = streak = 0
    previous = None
    reason = "waiting for D435i timestamps to settle"
    keys = ("color_frame", "depth_frame", "color_source_ns", "depth_source_ns")
    while True:
        if on_wait is not None:
            on_wait()
        frames = pipe.wait_for_frames(1000)
        received = HostClock.now()
        count += 1
        if received.mono_ns >= deadline:
            phase = "preview recovery" if recovery else "warmup"
            raise TimeoutError(f"D435i {phase} timed out after {count} pairs: {reason}")
        if count <= skip:
            clock = received
            continue
        try:
            capture = frameset(frames, clock, received, check_rgb_age=True)
            meta = capture.metadata
            if previous is not None and any(meta[k] <= previous[k] for k in keys):
                raise FrameSyncError("repeated or regressing RGB-D pair")
        except FrameSyncError as exc:
            reason = str(exc)
            streak = 0
            previous = None
            clock = received
            continue
        previous = meta
        streak += 1
        if streak == required:
            return received, count, capture


class Sampler:
    """10 Hz grid, at most one unique frameset within 20 ms. Missing slots remain visible."""

    def __init__(self):
        self.next_ns = None
        self.last = None

    def push(self, capture: Capture) -> list[tuple[int, Capture | None]]:
        stamp = capture.snapshot.depth_ns
        if self.next_ns is None:
            self.next_ns = stamp
        if self.last is not None:
            if (
                stamp < self.last.snapshot.depth_ns
                or capture.snapshot.rgb_ns < self.last.snapshot.rgb_ns
                or any(
                    capture.metadata[key] < self.last.metadata[key] for key in ("color_frame", "depth_frame")
                )
            ):
                raise ValueError("regressing D435i clock or frame number")
            if (
                stamp == self.last.snapshot.depth_ns
                or capture.snapshot.rgb_ns == self.last.snapshot.rgb_ns
                or any(
                    capture.metadata[key] == self.last.metadata[key] for key in ("color_frame", "depth_frame")
                )
            ):
                return []
        self.last = capture
        selected = []
        while stamp > self.next_ns + 20_000_000:
            selected.append((self.next_ns, None))
            self.next_ns += 100_000_000
        if stamp >= self.next_ns - 20_000_000:
            selected.append((self.next_ns, capture))
            self.next_ns += 100_000_000
        return selected
