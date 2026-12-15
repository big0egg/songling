"""Deterministic reference pipeline for rectified Z16 pinhole images."""

import numpy as np
from numpy.typing import ArrayLike

from lerobot.common.piper import POINTS, vector


def farthest_points(points: np.ndarray, count: int) -> np.ndarray:
    """Greedy FPS starting farthest from the centroid, with stable input ordering."""
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("expected finite [N,3] points")
    if count <= 0 or len(points) < count:
        raise ValueError(f"need {count} candidates after crop and voxel filtering, got {len(points)}")
    chosen = np.empty(count, dtype=np.intp)
    nearest = np.full(len(points), np.inf, dtype=np.float32)
    index = np.linalg.norm(points - points.mean(axis=0), axis=1).argmax()
    for i in range(count):
        chosen[i] = index
        delta = points - points[index]
        np.minimum(nearest, np.einsum("ij,ij->i", delta, delta), out=nearest)
        index = nearest.argmax()
        if i + 1 < count and nearest[index] <= 0:
            raise ValueError("not enough distinct points")
    return points[chosen]


def vector_distance(points: np.ndarray, tcp: np.ndarray) -> np.ndarray:
    delta = points - vector(tcp, 3, "measured TCP")
    return np.column_stack((delta, np.linalg.norm(delta, axis=1))).astype(np.float32)


class PointCloudPipeline:
    """All output points and displacements are in the follower's base frame, in metres."""

    def __init__(
        self,
        *,
        width: int,
        height: int,
        depth_scale: float,
        intrinsics: ArrayLike,
        base_from_depth: ArrayLike,
        lower: ArrayLike,
        upper: ArrayLike,
        voxel_size: float,
        num_points: int,
    ) -> None:
        if num_points != POINTS:
            raise ValueError(f"PiPER v0.1 requires {POINTS} points")
        if (
            min(width, height, depth_scale, voxel_size) <= 0
            or not np.isfinite([depth_scale, voxel_size]).all()
        ):
            raise ValueError("invalid camera or voxel scale")
        self.lower = vector(lower, 3, "lower")
        self.upper = vector(upper, 3, "upper")
        if np.any(self.lower >= self.upper):
            raise ValueError("invalid workspace limits")
        self.voxel_size = voxel_size
        self.grid_shape = np.floor((self.upper - self.lower) / self.voxel_size).astype(np.int64) + 1
        self.depth_scale = depth_scale
        k = np.asarray(intrinsics, dtype=np.float32)
        t = np.asarray(base_from_depth, dtype=np.float32)
        if (
            k.shape != (3, 3)
            or not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose([k[0, 1], k[1, 0]], 0)
            or not np.allclose(k[2], [0, 0, 1])
        ):
            raise ValueError("invalid camera intrinsics")
        if (
            t.shape != (4, 4)
            or not np.isfinite(t).all()
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)
        ):
            raise ValueError("base_from_depth must be a rigid transform")
        v, u = np.indices((height, width), dtype=np.float32)
        pixels = np.stack((u, v, np.ones_like(u)), axis=-1)
        self.rays = pixels @ (t[:3, :3] @ np.linalg.inv(k)).T
        self.origin = t[:3, 3]

    def __call__(self, depth: np.ndarray, tcp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if depth.dtype != np.uint16 or depth.shape != self.rays.shape[:2]:
            raise ValueError("expected Z16 depth matching calibration resolution")
        points = self.rays * (depth.astype(np.float32) * self.depth_scale)[..., None] + self.origin
        valid = (depth > 0) & ((points >= self.lower) & (points <= self.upper)).all(axis=-1)
        cloud = points[valid]
        # Keep actual points, ordered by voxel. Avoid averaging points across depth edges.
        voxels = np.floor((cloud - self.lower) / self.voxel_size).astype(np.int64)
        cell_ids = np.ravel_multi_index(voxels.T, self.grid_shape)
        _, indices = np.unique(cell_ids, return_index=True)
        xyz = farthest_points(cloud[indices], POINTS)
        return xyz, vector_distance(xyz, tcp)
