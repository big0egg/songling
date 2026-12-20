"""PiPER inference acceleration tests. No camera, CAN or training dataset required."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from lerobot.common.piper import DISTANCE, STATE
from lerobot.policies import FlowDP3Config, get_policy_class
from lerobot.processor.piper_geometry import PointCloudPipeline
from lerobot.rollout.configs import PiperShadowStrategyConfig
from lerobot.rollout.strategies.piper_shadow import prepare_acceleration


def test_acceleration_is_optional_and_capture_failure_retains_original_policy():
    policy = Mock(inference_graph=None)
    robot = SimpleNamespace(gpu_geometry=None)
    cfg = PiperShadowStrategyConfig()
    prepare_acceleration(robot, policy, cfg)
    policy.enable_inference_graph.assert_not_called()
    cfg.cuda_graphs = cfg.gpu_geometry = True
    policy.enable_inference_graph.side_effect = RuntimeError("unsupported capture")
    with patch.dict(
        "sys.modules", {"lerobot.processor.piper_geometry.cuda_geometry": None}
    ):
        prepare_acceleration(robot, policy, cfg)
    policy.enable_inference_graph.assert_called_once()
    assert robot.gpu_geometry is None and policy.inference_graph is None


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@pytest.mark.gpu
@requires_cuda
@pytest.mark.parametrize("focal,backend", [(200, "cuda"), (100, "cuda_cpu_fps")])
def test_cuda_depth_matches_first_in_voxel_and_cpu_order(focal, backend):
    pytest.importorskip("triton")
    from lerobot.processor.piper_geometry.cuda_geometry import CudaGeometry

    ref = PointCloudPipeline(
        width=144,
        height=96,
        depth_scale=0.001,
        intrinsics=np.diag([focal, focal, 1]),
        base_from_depth=np.eye(4),
        lower=[0, 0, 1],
        upper=[1.5, 1.0, 1.01],
        voxel_size=0.008,
        num_points=2048,
    )
    gpu = CudaGeometry(ref)
    tcp = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    depth = np.full((96, 144), 1000, dtype=np.uint16)
    # Include 0.56 / 0.008 on a voxel boundary, holes and repeated distances.
    for offset in (0, 1):
        depth[offset::7, ::3] = 0
        a, b = {}, {}
        xyz, vectors = ref(depth, tcp, a)
        x, v = gpu(depth, tcp, b)
        np.testing.assert_array_equal(x, xyz)
        np.testing.assert_array_equal(v, vectors)
        assert b["geometry_backend"] == backend
        for key in ("voxel_points", "depth_points", "crop_points"):
            assert a[key] == b[key]
    with pytest.raises(ValueError, match="candidates"):
        gpu(np.zeros_like(depth), tcp)
    with pytest.raises(ValueError, match="Z16"):
        gpu(depth.astype(np.float32), tcp)


@pytest.mark.gpu
@requires_cuda
@torch.inference_mode()
def test_capture_preserves_draws_across_resets_and_keeps_checks():
    cfg = FlowDP3Config(
        device="cuda", num_points=512, down_dims=(16, 32, 64), num_inference_steps=2
    )
    policy = get_policy_class("flowdp3")(cfg).eval().cuda()
    xyz = torch.randn(1, 1, 512, 3, device="cuda") * 0.1
    obs = {
        STATE: torch.randn(1, 1, 23, device="cuda"),
        DISTANCE: torch.cat((xyz, xyz.norm(dim=-1, keepdim=True)), -1),
    }
    noise = torch.randn(1, 16, 7, device="cuda")
    with torch.backends.cudnn.flags(enabled=False, allow_tf32=False):
        reference = policy.predict_action_chunk(obs, noise=noise)
        torch.cuda.manual_seed(42)
        expected = [policy.predict_action_chunk(obs) for _ in range(2)]
        policy.enable_inference_graph()
        assert policy.cloud_encoder.debug_checks
        policy.select_action(obs, noise=noise)
        first = policy.last_action_chunk
        policy.reset()
        torch.cuda.manual_seed(42)
        result = [policy.predict_action_chunk(obs) for _ in range(2)]
        assert torch.equal(reference[:, :8], first)
        assert all(torch.equal(a, b) for a, b in zip(expected, result, strict=True))
        assert not torch.equal(result[0], result[1])
        with pytest.raises(ValueError, match="noise"):
            policy.predict_action_chunk(obs, noise=noise[:, :1])
        obs[DISTANCE][0, 0, 0, 3] += 1
        with pytest.raises(ValueError, match="inconsistent"):
            policy.predict_action_chunk(obs)
        obs[STATE][0, 0, 0] = torch.nan
        with pytest.raises(ValueError, match="finite"):
            policy.predict_action_chunk(obs)
