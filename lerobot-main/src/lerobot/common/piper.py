"""Shared PiPER storage conventions. All lengths are metres and all angles are radians."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

STATE = "observation.state"
CLOUD = "observation.point_cloud"
DISTANCE = "observation.pointcloud_distance"
ACTION_JOINT = "action_joint"
ACTION_EE = "action_ee"
JOINTS = tuple(f"q{i}" for i in range(1, 7))
TCP = ("tcp_x", "tcp_y", "tcp_z")
ROT6D = ("r00", "r10", "r20", "r01", "r11", "r21")  # first two columns
POSE = TCP + ROT6D
GRIP = ("gripper_width",)
STATE_NAMES = JOINTS + tuple(f"dq{i}" for i in range(1, 7)) + POSE + GRIP + ("gripper_effort",)
ACTION_NAMES = {ACTION_JOINT: JOINTS + GRIP, ACTION_EE: POSE + GRIP}
POINTS = 512


def vector(values: ArrayLike, size: int, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape != (size,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be a finite ({size},) vector")
    return arr


def checked_pose(pose: ArrayLike) -> np.ndarray:
    pose = vector(pose, 9, "TCP XYZ + Rot6D")
    columns = pose[3:].reshape(2, 3)
    if not np.allclose(columns @ columns.T, np.eye(2), atol=1e-4):
        raise ValueError("Rot6D must contain two orthonormal columns")
    return pose


def build_state(q: ArrayLike, dq: ArrayLike, tcp_pose: ArrayLike, width: float, effort: float) -> np.ndarray:
    """Fixed S4. Effort is reported gripper torque, not a contact force."""
    if width < 0:
        raise ValueError("negative measured gripper width")
    return np.concatenate(
        (
            vector(q, 6, "q"),
            vector(dq, 6, "dq"),
            checked_pose(tcp_pose),
            vector([width, effort], 2, "gripper feedback"),
        )
    )


def build_actions(
    target_q: ArrayLike, width: float, forward_kinematics: Callable[[np.ndarray], np.ndarray]
) -> dict[str, np.ndarray]:
    """Generate both labels from one target, never from the measured state."""
    q = vector(target_q, 6, "joint target")
    grip = vector([width], 1, "target width")
    if width < 0:
        raise ValueError("negative target gripper width")
    pose = checked_pose(forward_kinematics(q))
    return {ACTION_JOINT: np.concatenate((q, grip)), ACTION_EE: np.concatenate((pose, grip))}
