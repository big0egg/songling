"""Construct one PiPER observation with the same inputs and checks as RawEpisode."""

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from lerobot.cameras.realsense.rgbd_stream import Capture
from lerobot.common.piper import DISTANCE, STATE
from lerobot.datasets.piper.real_recorder import check_geometry
from lerobot.datasets.piper.synchronizer import PERIOD, sample_feedback

if TYPE_CHECKING:
    from lerobot.robots.piper.stream import Cycle

    from .calibration import Workspace
    from .cuda_geometry import CudaGeometry


@dataclass
class Observation:
    metrics: dict
    capture: Capture | None = None
    state: np.ndarray | None = None
    xyz: np.ndarray | None = None
    vectors: np.ndarray | None = None

    def inputs(self) -> dict[str, np.ndarray]:
        if self.state is None or self.vectors is None:
            raise ValueError("incomplete observation")
        return {STATE: self.state, DISTANCE: self.vectors}

    def pair(self, previous: "Observation") -> dict[str, np.ndarray]:
        if self.metrics["planned_ns"] - previous.metrics["planned_ns"] != PERIOD:
            raise ValueError("non-consecutive PiPER observations")
        before = previous.inputs()
        return {key: np.stack((before[key], value)) for key, value in self.inputs().items()}


def build_observation(
    planned_ns: int,
    capture: Capture | None,
    feedback: list["Cycle"],
    ws: "Workspace",
    tolerance_ms: float,
    gpu_geometry: "CudaGeometry | None" = None,
) -> Observation:
    metrics = {"planned_ns": planned_ns}
    if capture is None:
        return Observation(metrics | {"error": "missing_frameset"})
    start = time.monotonic_ns()
    snap = capture.snapshot
    received = capture.metadata["received_ns"]
    metrics.update(
        capture.metadata,
        rgb_ns=snap.rgb_ns,
        depth_ns=snap.depth_ns,
        camera_ms=(received - snap.depth_ns) / 1e6,
        prepare_ms=(start - received) / 1e6,
    )
    try:
        aligned = sample_feedback(feedback, snap.rgb_ns, snap.depth_ns, ws.tool, tolerance_ms)
        state = np.asarray(aligned.pop("state"), dtype=np.float32)
        metrics.update(aligned, sync_ms=(time.monotonic_ns() - start) / 1e6)
        geometry = gpu_geometry if gpu_geometry is not None else ws.geometry
        xyz, vectors = geometry(snap.depth, state[12:15], metrics)
        metrics.setdefault("geometry_backend", "cpu")
        check_geometry(xyz, vectors, state, ws.geometry.num_points)
    except ValueError as exc:
        return Observation(metrics | {"error": str(exc)}, capture)
    metrics["observation_ready_ns"] = time.monotonic_ns()
    return Observation(metrics, capture, state, xyz, vectors)
