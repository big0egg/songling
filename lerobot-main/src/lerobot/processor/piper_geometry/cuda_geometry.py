"""Optional single-reader CUDA path for live PiPER depth, preserving the CPU point order."""

from time import perf_counter_ns

import numpy as np
import torch
import triton
import triton.language as tl
from triton.errors import TritonError

from .pipeline import PointCloudPipeline, farthest_points, vector_distance

_CAPACITY = 8192


@triton.jit(do_not_specialize=["size", "start"], do_not_specialize_on_alignment=["size", "start"])
def _fps(points, chosen, size, start, count: tl.constexpr, block: tl.constexpr):
    # One block owns the nearest distances for the entire sequential greedy search.
    lane = tl.arange(0, block)
    x = tl.load(points + 3 * lane, lane < size, 0.0)
    y = tl.load(points + 3 * lane + 1, lane < size, 0.0)
    z = tl.load(points + 3 * lane + 2, lane < size, 0.0)
    nearest = tl.where(lane < size, float("inf"), -1.0)
    index = start.to(tl.int32)
    for i in range(count):
        tl.store(chosen + i, index)
        dx = x - tl.load(points + 3 * index)
        dy = y - tl.load(points + 3 * index + 1)
        dz = z - tl.load(points + 3 * index + 2)
        nearest = tl.minimum(nearest, dx * dx + dy * dy + dz * dz)
        index = tl.argmax(nearest, axis=0, tie_break_left=True)


class CudaGeometry:
    """Accelerate projection, cropping, first-in-voxel filtering and greedy FPS."""

    def __init__(self, reference: PointCloudPipeline):
        self.reference = reference
        cells = int(np.prod(reference.grid_shape))
        if cells >= 2**31 or reference.num_points > _CAPACITY:
            raise ValueError("unsupported CUDA voxel grid or sample count")
        self.stream = torch.cuda.Stream()
        with torch.cuda.stream(self.stream):
            self.rays = torch.from_numpy(reference.rays).cuda()
            self.origin = torch.from_numpy(reference.origin).cuda()
            self.lower = torch.from_numpy(reference.lower).cuda()
            self.upper = torch.from_numpy(reference.upper).cuda()
            # A Python scalar divisor can become multiplication by a rounded
            # reciprocal on CUDA. At 0.56 / 0.008 that puts a point in cell 69.
            self.voxel = torch.full((3,), reference.voxel_size, dtype=torch.float32, device="cuda")
            self.pixels = torch.arange(self.rays.numel() // 3, device="cuda", dtype=torch.int32)
            self.grid = torch.empty(cells + 1, device="cuda", dtype=torch.int32)
            self.chosen = torch.empty(reference.num_points, device="cuda", dtype=torch.int32)
            self.events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
            # Compile before starting the camera. The block size and executable are
            # independent of both the number of occupied cells and the seed index.
            try:
                self._select(self.rays.view(-1, 3)[:_CAPACITY], 0)
            except TritonError as exc:
                raise RuntimeError("failed to compile CUDA FPS") from exc
            self.stream.synchronize()

    def _select(self, points: torch.Tensor, seed: int) -> None:
        _fps[(1,)](
            points,
            self.chosen,
            len(points),
            seed,
            self.reference.num_points,
            _CAPACITY,
            num_warps=16,
            enable_fp_fusion=False,
        )

    @torch.inference_mode()
    def __call__(
        self, depth: np.ndarray, tcp: np.ndarray, metrics: dict | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        ref = self.reference
        if depth.dtype != np.uint16 or depth.shape != ref.rays.shape[:2]:
            raise ValueError("expected Z16 depth matching calibration resolution")
        start = perf_counter_ns()
        with torch.cuda.stream(self.stream):
            a, b, c, d = self.events
            a.record()
            z = torch.from_numpy(np.ascontiguousarray(depth)).cuda().float()
            points = self.rays * (z * ref.depth_scale).unsqueeze(-1) + self.origin
            b.record()
            valid = (z > 0) & ((points >= self.lower) & (points <= self.upper)).all(-1)
            cropped = valid.sum()
            c.record()
            # Match np.unique(return_index=True): take the smallest raster index
            # per voxel, then enumerate the occupied cells in increasing order.
            v = ((points - self.lower) / self.voxel).floor().int()
            _, ny, nz = map(int, ref.grid_shape)
            ids = (v[..., 0] * ny + v[..., 1]) * nz + v[..., 2]
            ids = torch.where(valid, ids, len(self.grid) - 1).flatten().long()
            self.grid.fill_(len(self.pixels))
            self.grid.scatter_reduce_(0, ids, self.pixels, "amin")
            first = self.grid[:-1]
            raster = first[first != len(self.pixels)].long()
            candidates = points.view(-1, 3)[raster]
            d.record()
            # Preserve NumPy's reduction order for the centroid. A near tie at
            # this step can change the entire 2048-point sequence.
            host = candidates.cpu().numpy()
            filtered = perf_counter_ns()
            if len(host) < ref.num_points:
                raise ValueError(
                    f"need {ref.num_points} candidates after crop and voxel filtering, got {len(host)}"
                )
            if len(host) > _CAPACITY:
                xyz = farthest_points(host, ref.num_points)
                backend = "cuda_cpu_fps"
            else:
                seed = np.linalg.norm(host - host.mean(axis=0), axis=1).argmax()
                self._select(candidates, int(seed))
                indices = self.chosen.cpu().numpy()
                if len(np.unique(indices)) != ref.num_points:
                    raise ValueError("not enough distinct points")
                xyz = host[indices]
                backend = "cuda"
            sampled = perf_counter_ns()
            relative = vector_distance(xyz, tcp)
            if metrics is not None:
                metrics.update(
                    geometry_backend=backend,
                    depth_points=int(np.count_nonzero(depth)),
                    crop_points=int(cropped.item()),
                    voxel_points=len(host),
                    project_ms=a.elapsed_time(b),
                    crop_ms=b.elapsed_time(c),
                    voxel_ms=c.elapsed_time(d),
                    fps_ms=(sampled - filtered) / 1e6,
                    vector_ms=(perf_counter_ns() - sampled) / 1e6,
                )
                metrics["geometry_ms"] = (perf_counter_ns() - start) / 1e6
        return xyz, relative
