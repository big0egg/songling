"""PointNet++ SSG baseline: local XYZ + raw features, LayerNorm, global max.

Pure PyTorch adaptation with two SA levels; no explicit anchors or relation attention.
"""

import math

import torch
from torch import nn

from .ee_relation_pointnetpp_encoder import (
    _positive_int,
    _shared_mlp,
    ball_query_indices,
    farthest_point_indices,
    gather_points,
    masked_max,
)


class PointNetPPEncoder(nn.Module):
    def __init__(
        self,
        radius1=None,
        radius2=None,
        input_dim=4,
        output_dim=64,
        num_centers=(128, 32),
        num_neighbors=(32, 32),
        geometry_backend="torch",
        debug_checks=False,
    ):
        super().__init__()
        if input_dim not in (3, 4):
            raise ValueError("PointNet++ input_dim must be 3 or 4")
        if len(num_centers) != 2 or len(num_neighbors) != 2:
            raise ValueError("num_centers and num_neighbors must contain two integers")
        self.num_centers = tuple(_positive_int(x, "num_centers") for x in num_centers)
        self.num_neighbors = tuple(_positive_int(x, "num_neighbors") for x in num_neighbors)
        if self.num_centers[1] > self.num_centers[0]:
            raise ValueError("SA2 center count must not exceed SA1 center count")
        for name, value in (("radius1", radius1), ("radius2", radius2)):
            if value is None or not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(
                    f"{name} must be configured as a finite positive radius in input coordinate units"
                )
        if geometry_backend != "torch":
            raise ValueError("Only geometry_backend='torch' is implemented")
        self.radius1, self.radius2 = float(radius1), float(radius2)
        self.input_dim = input_dim
        self.output_dim = _positive_int(output_dim, "output_dim")
        self.debug_checks = bool(debug_checks)
        self.sa1 = _shared_mlp((3 + input_dim, 64, 64, 128))
        self.sa2 = _shared_mlp((131, 128, 128, 256))
        self.global_mlp = _shared_mlp((259, 256))
        self.output_projection = nn.Linear(256, output_dim)

    def forward(self, geometry_xyz, point_features=None, return_debug=False):
        if point_features is None:
            point_features = geometry_xyz
            geometry_xyz = point_features[..., :3]
        if (
            geometry_xyz.ndim != 3
            or geometry_xyz.shape[-1] != 3
            or geometry_xyz.shape[0] == 0
            or geometry_xyz.shape[1] < self.num_centers[0]
        ):
            raise ValueError(
                f"Expected [B,N>= {self.num_centers[0]},3] geometry, got {tuple(geometry_xyz.shape)}"
            )
        if point_features.shape != geometry_xyz.shape[:2] + (self.input_dim,):
            raise ValueError(
                f"Expected [B,N,{self.input_dim}] point_features, got {tuple(point_features.shape)}"
            )
        if not geometry_xyz.is_floating_point() or not point_features.is_floating_point():
            raise ValueError("Geometry and features must be floating point tensors")
        if (self.debug_checks or return_debug) and (
            not torch.isfinite(geometry_xyz).all() or not torch.isfinite(point_features).all()
        ):
            raise ValueError("Point cloud contains NaN/Inf")
        i1 = farthest_point_indices(geometry_xyz, self.num_centers[0])
        u1 = gather_points(geometry_xyz, i1)
        j1, m1 = ball_query_indices(geometry_xyz, u1, self.radius1, self.num_neighbors[0])
        g1 = torch.cat(
            (gather_points(geometry_xyz, j1) - u1.unsqueeze(2), gather_points(point_features, j1)), dim=-1
        )
        h1 = masked_max(self.sa1(g1), m1)
        i2 = farthest_point_indices(u1, self.num_centers[1])
        u2 = gather_points(u1, i2)
        j2, m2 = ball_query_indices(u1, u2, self.radius2, self.num_neighbors[1])
        g2 = torch.cat((gather_points(u1, j2) - u2.unsqueeze(2), gather_points(h1, j2)), dim=-1)
        h2 = masked_max(self.sa2(g2), m2)
        # ManiSkill SSG reads the center coordinates together with the SA2 features.
        regions = self.global_mlp(torch.cat((u2, h2), dim=-1))
        output = self.output_projection(regions.max(dim=1).values)
        if not return_debug:
            return output
        return output, {
            "U1": u1,
            "U2": u2,
            "H1": h1,
            "H2": h2,
            "g1": g1,
            "g2": g2,
            "center_indices1": i1,
            "center_indices2": i2,
            "neighbor_indices1": j1,
            "neighbor_indices2": j2,
            "mask1": m1,
            "mask2": m2,
        }
