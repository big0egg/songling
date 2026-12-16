"""Native, unaligned RGB8/Z16 framesets with a measured host-to-monotonic offset."""

import time
from dataclasses import dataclass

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


def frameset(frames, clock: HostClock, received: HostClock) -> Capture:
    color, depth = frames.get_color_frame(), frames.get_depth_frame()
    if not color or not depth:
        raise ValueError("missing RGB-D pair")
    domain = str(color.get_frame_timestamp_domain()).split(".")[-1]
    if domain != "global_time" or depth.get_frame_timestamp_domain() != color.get_frame_timestamp_domain():
        raise ValueError("D435i needs matching global_time timestamps")
    rgb_ns, depth_ns = (round(f.get_timestamp() * 1e6) for f in (color, depth))
    skew = received.offset - clock.offset
    if abs(skew) > 2_000_000 or not -10_000_000 <= received.wall_ns - depth_ns <= 200_000_000:
        raise ValueError("clock step or stale frameset")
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
