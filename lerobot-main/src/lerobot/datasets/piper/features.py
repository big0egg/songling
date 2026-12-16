"""LeRobot v3 schema for a single follower with two simultaneous target labels."""

import numpy as np

from lerobot.cameras.realsense.rgbd_snapshot import RGBDSnapshot
from lerobot.common.piper import (
    ACTION_EE,
    ACTION_JOINT,
    ACTION_NAMES,
    CLOUD,
    DISTANCE,
    POINTS,
    STATE,
    STATE_NAMES,
    check_point_count,
    checked_pose,
    vector,
)
from lerobot.processor.piper_geometry import PointCloudPipeline
from lerobot.robots.piper import PiperSample

RGB = "observation.images.front"
DEPTH = "observation.images.front_depth_z16"
CLOCKS = ("aux.time_rgb_ns", "aux.time_depth_ns", "aux.time_feedback_ns", "aux.time_target_ns")


def piper_features(width: int, height: int, num_points: int = POINTS) -> dict:
    check_point_count(num_points)
    features = {
        key: {"dtype": "float32", "shape": (len(names),), "names": list(names)}
        for key, names in {STATE: STATE_NAMES, **ACTION_NAMES}.items()
    }
    for key, channels in ((CLOUD, 3), (DISTANCE, 4)):
        features[key] = {"dtype": "float32", "shape": (num_points, channels), "names": ["point", "channel"]}
    for key, channels in ((RGB, 3), (DEPTH, 1)):
        features[key] = {
            "dtype": "image",
            "shape": (height, width, channels),
            "names": ["height", "width", "channels"],
        }
    features[DEPTH]["info"] = {"is_depth_map": True, "depth_unit": "mm"}
    for key in CLOCKS:
        features[key] = {"dtype": "int64", "shape": (1,), "names": None}
    return features


def build_frame(
    snapshot: RGBDSnapshot, sample: PiperSample, geometry: PointCloudPipeline, max_skew_ms: float, task: str
) -> dict:
    times = (snapshot.rgb_ns, snapshot.depth_ns, sample.feedback_ns, sample.target_ns)
    if (
        min(times) < 0
        or not np.isfinite(max_skew_ms)
        or max_skew_ms <= 0
        or max(times) - min(times) > max_skew_ms * 1e6
    ):
        raise ValueError("invalid timestamps or synchronization tolerance exceeded")
    if snapshot.rgb.dtype != np.uint8 or snapshot.rgb.shape != (*snapshot.depth.shape, 3):
        raise ValueError("expected uint8 RGB matched to depth resolution")
    if not np.isclose(geometry.depth_scale, 0.001, rtol=1e-6, atol=0):
        raise ValueError("v0.1 Z16 storage expects one millimetre per count")
    state = vector(sample.state, len(STATE_NAMES), STATE)
    checked_pose(state[12:21])
    labels = {key: vector(sample.labels[key], len(names), key) for key, names in ACTION_NAMES.items()}
    checked_pose(labels[ACTION_EE][:9])
    if state[21] < 0 or labels[ACTION_JOINT][-1] < 0 or labels[ACTION_JOINT][-1] != labels[ACTION_EE][-1]:
        raise ValueError("invalid gripper width or labels with inconsistent targets")
    xyz, relative = geometry(snapshot.depth, state[12:15])
    return {
        "task": task,
        STATE: state,
        CLOUD: xyz,
        DISTANCE: relative,
        RGB: snapshot.rgb,
        DEPTH: snapshot.depth[..., None],
        **labels,
        **{key: np.array([value], dtype=np.int64) for key, value in zip(CLOCKS, times, strict=True)},
    }
