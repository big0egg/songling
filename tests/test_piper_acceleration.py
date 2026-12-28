"""PiPER inference acceleration tests. No camera, CAN or training dataset required."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import draccus
import numpy as np
import pytest
import torch
import yaml
from lerobot.common.piper import ACTION_EE, ACTION_JOINT, DISTANCE, STATE
from lerobot.policies import FlowDP3Config, get_policy_class
from lerobot.processor.piper_geometry import PointCloudPipeline
from lerobot.rollout.configs import PiperShadowStrategyConfig, RolloutStrategyConfig
from lerobot.rollout.strategies.piper_shadow import prepare_acceleration


@pytest.mark.parametrize("suffix", ["", "_rtc", "_execute"])
@pytest.mark.parametrize("action_key", [ACTION_JOINT, ACTION_EE])
@torch.no_grad()
def test_d_rollout_sampling_before_capture(suffix: str, action_key: str) -> None:
    path = Path(f"configs/inference/piper_flowdp3{suffix}.yaml")
    strategy = draccus.decode(
        RolloutStrategyConfig, yaml.safe_load(path.read_text())["strategy"]
    )
    assert isinstance(strategy, PiperShadowStrategyConfig)
    assert strategy.d_sa_centers == (256, 128)
    strategy.gpu_geometry = False
    cfg = FlowDP3Config(action_key=action_key, down_dims=(8, 16, 32), radius2=0.14)
    policy = get_policy_class("flowdp3")(cfg).eval()
    encoder = policy.cloud_encoder
    assert encoder.num_centers == (128, 32)
    captured = []
    with patch.object(
        policy, "enable_inference_graph", lambda: captured.append(encoder.num_centers)
    ):
        prepare_acceleration(SimpleNamespace(gpu_geometry=None), policy, strategy)
    assert captured == ([(256, 128)] if strategy.cuda_graphs else [])
    assert cfg.num_points == 2048 and encoder.num_neighbors == (32, 32)
    assert (encoder.radius1, encoder.radius2) == (0.04, 0.14)
    xyz = torch.randn(1, 2048, 3) * 0.1
    _, info = encoder(
        torch.cat((xyz, xyz.norm(dim=-1, keepdim=True)), -1), return_debug=True
    )
    assert info["center_indices1"].shape == (1, 256)
    assert info["center_indices2"].shape == (1, 128)


def test_d_sampling_override_is_scoped_and_checked() -> None:
    robot = SimpleNamespace(gpu_geometry=None)
    policy = Mock(inference_graph=None)
    policy.config.num_points = 2048
    policy.config.ablation = "B"
    policy.cloud_encoder.num_centers = (128, 32)
    prepare_acceleration(
        robot, policy, PiperShadowStrategyConfig(d_sa_centers=(256, 128))
    )
    assert policy.cloud_encoder.num_centers == (128, 32)
    policy.config.ablation = "D"
    prepare_acceleration(robot, policy, PiperShadowStrategyConfig())
    assert policy.cloud_encoder.num_centers == (128, 32)
    for centers in [(128, 256), (256, 0), (2049, 128)]:
        with pytest.raises(ValueError, match="SA2"):
            prepare_acceleration(
                robot, policy, PiperShadowStrategyConfig(d_sa_centers=centers)
            )
    assert policy.cloud_encoder.num_centers == (128, 32)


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
@pytest.mark.parametrize("steps", [1, 2])
@torch.inference_mode()
def test_capture_preserves_draws_across_resets_and_keeps_checks(steps):
    cfg = FlowDP3Config(
        device="cuda",
        num_points=512,
        down_dims=(16, 32, 64),
        num_inference_steps=2,
        n_obs_steps=steps,
    )
    policy = get_policy_class("flowdp3")(cfg).eval().cuda()
    xyz = torch.randn(1, steps, 512, 3, device="cuda") * 0.1
    obs = {
        STATE: torch.randn(1, steps, 23, device="cuda"),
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
