"""Rectified RGB-D pair with timestamps in a shared monotonic clock domain."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RGBDSnapshot:
    rgb_ns: int
    depth_ns: int
    rgb: np.ndarray
    depth: np.ndarray


def mock_snapshot(timestamp_ns: int, width: int, height: int) -> RGBDSnapshot:
    """A moving 5 cm block above a plane. Depth is exactly one millimetre per count."""
    depth = np.full((height, width), 750, dtype=np.uint16)
    depth[:2] = 0
    depth[0, -1] = 65535  # Out of crop. Exercise all 16 bits on disk and during decoding.
    rgb = np.full((height, width, 3), 155, dtype=np.uint8)
    x = int(width * (0.5 + 0.15 * np.sin(timestamp_ns * 1e-9)))
    y = height // 2
    block = np.s_[y - 20 : y + 20, x - 20 : x + 20]
    depth[block] = 700
    rgb[block] = (245, 104, 28)
    return RGBDSnapshot(timestamp_ns, timestamp_ns, rgb, depth)
