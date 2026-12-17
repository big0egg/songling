"""Versioned P02 workspace, native D435i intrinsics and fingertip TCP geometry."""

import hashlib
import json
from functools import cached_property

import cv2
import numpy as np

from lerobot.common.piper import checked_pose
from lerobot.robots.piper.passive import _pose

from .pipeline import PointCloudPipeline


def transform(pose: np.ndarray) -> np.ndarray:
    x, y = pose[3:6], pose[6:9]
    out = np.eye(4)
    out[:3, :3] = np.column_stack((x, y, np.cross(x, y)))
    out[:3, 3] = pose[:3]
    return out


def pose9(matrix: np.ndarray) -> np.ndarray:
    return checked_pose(np.r_[matrix[:3, 3], matrix[:3, 0], matrix[:3, 1]])


def interpolate_pose(a: np.ndarray, b: np.ndarray, fraction: float) -> np.ndarray:
    """Geodesic rotation interpolation, linear translation, then apply the tool offset."""
    x, y = transform(a), transform(b)
    axis = cv2.Rodrigues(x[:3, :3].T @ y[:3, :3])[0]
    x[:3, :3] = x[:3, :3] @ cv2.Rodrigues(axis * fraction)[0]
    x[:3, 3] += fraction * (y[:3, 3] - x[:3, 3])
    return x


def digest(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


class Workspace:
    def __init__(self, profile: dict):
        self.profile = profile
        payload = {k: v for k, v in profile.items() if k != "calibration_id"}
        if profile["calibration_id"] != digest(payload) or profile["schema"] != "piper-workspace-v3":
            raise ValueError("workspace schema or calibration hash mismatch")
        self.camera = camera = profile["camera"]
        depth = camera["depth"]
        if (
            camera["fps"] != 30
            or (depth["width"], depth["height"]) != (640, 480)
            or np.any(depth["coeffs"])
            or not np.isclose(camera["depth_scale_m"], 0.001, rtol=1e-6, atol=0)
        ):
            raise ValueError("expected native 640x480 rectified depth, 30 Hz, millimetre Z16")
        self.tool = np.asarray(profile["T_E_G"], dtype=float)
        if (
            self.tool.shape != (4, 4)
            or not np.isfinite(self.tool).all()
            or not np.allclose(self.tool[3], [0, 0, 0, 1])
        ):
            raise ValueError("invalid fingertip transform")
        pose9(self.tool)
        if not np.allclose(np.cross(self.tool[:3, 0], self.tool[:3, 1]), self.tool[:3, 2], atol=1e-5):
            raise ValueError("invalid tool rotation")
        self.geometry = PointCloudPipeline(
            width=640,
            height=480,
            depth_scale=camera["depth_scale_m"],
            intrinsics=[[depth["fx"], 0, depth["cx"]], [0, depth["fy"], depth["cy"]], [0, 0, 1]],
            base_from_depth=profile["T_B_D"],
            **profile["crop"],
        )

    def require_real(self) -> None:
        p = self.profile
        # Older demonstration archives use the status "reviewed".
        if (
            p["status"] not in ("demonstration", "reviewed")
            or p["arm"] != "P02"
            or not p["camera"]["serial"]
            or p.get("tcp", {}).get("method") not in ("nominal", "measured", "pivot")
            or np.allclose(self.tool[:3, 3], 0)
            or p["mapping"] != "P01_to_P02_identity"
        ):
            raise ValueError("review fingertip TCP, P02 camera and P01/P02 mapping first")

    @cached_property
    def fk(self):
        from piper_sdk import C_PiperForwardKinematics

        return C_PiperForwardKinematics(dh_is_offset=1)

    def target_pose(self, q: np.ndarray) -> np.ndarray:
        raw = np.asarray(self.fk.CalFK(q.tolist())[-1])
        return pose9(transform(_pose(raw)) @ self.tool)
