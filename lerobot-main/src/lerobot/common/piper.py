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
POINTS = 2048
MIN_WIDTH_M = -0.001


class PiperObservationWindow:
    """Order consecutive control samples oldest first. Never retain a camera-owned buffer."""

    def __init__(self, steps: int, period_ns: int) -> None:
        if steps not in (1, 2):
            raise ValueError("PiPER supports one or two observation steps")
        self.steps = steps
        self.period_ns = period_ns
        self._previous: tuple[int, int, dict[str, np.ndarray]] | None = None

    def clear(self) -> None:
        self._previous = None

    def push(
        self, frame: dict[str, np.ndarray], planned_ns: int, depth_ns: int
    ) -> dict[str, np.ndarray] | None:
        if self.steps == 1:
            return frame
        previous = self._previous
        if previous is not None and depth_ns <= previous[1]:
            self.clear()
            return None
        self._previous = (planned_ns, depth_ns, {k: v.copy() for k, v in frame.items()})
        if previous is None or planned_ns - previous[0] != self.period_ns:
            return None
        return {k: np.stack((previous[2][k], v)) for k, v in frame.items()}


def check_point_count(count: int) -> int:
    """Use the recorded size for existing PiPER episodes, including the original 512-point format."""
    if not isinstance(count, int) or count not in (512, POINTS):
        raise ValueError(f"expected 512 or {POINTS} PiPER points, got {count}")
    return count


def correct_width(width_m: float) -> float:
    """P01 and P02 share the closed-jaw tolerance. Keep signed source samples separately."""
    if not np.isfinite(width_m) or width_m < MIN_WIDTH_M:
        raise ValueError("invalid gripper width below -1 mm or not finite")
    return max(0.0, float(width_m))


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
    width = correct_width(width)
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
    grip = vector([correct_width(width)], 1, "target width")
    pose = checked_pose(forward_kinematics(q))
    return {ACTION_JOINT: np.concatenate((q, grip)), ACTION_EE: np.concatenate((pose, grip))}
