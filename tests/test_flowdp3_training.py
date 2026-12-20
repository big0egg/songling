"""Offline contracts for the real PiPER exporter and the action model."""

import numpy as np
import pytest
import torch
from lerobot.common.piper import ACTION_EE, ACTION_JOINT, CLOUD, DISTANCE, STATE
from lerobot.datasets.compute_stats import aggregate_stats, get_feature_stats
from lerobot.datasets.piper.action_selector import PiperWindows
from lerobot.policies import FlowDP3Config, get_policy_class
from lerobot.policies.flowdp3.consistency import consistency_loss
from safetensors.torch import load_file, save_file


def test_singleton_cloud_aggregates_with_other_segments():
    values = np.arange(3 * 8 * 4, dtype=np.float32).reshape(3, 8, 4)
    stats = aggregate_stats(
        [
            {DISTANCE: get_feature_stats(x, axis=0, keepdims=False)}
            for x in (values[:2], values[2:])
        ]
    )[DISTANCE]
    np.testing.assert_allclose(stats["mean"], values.mean((0, 1)))
    np.testing.assert_array_equal(stats["count"], [3])


def test_stats_count_each_used_training_frame_once():
    values = torch.arange(34).float()[:, None]
    data = {STATE: values, "action": values}
    train = PiperWindows(data, [0, 1])
    assert train.fit_stats()["action"]["mean"].item() == 8
    assert train.fit_stats()[STATE]["mean"].item() == 1
    assert train[1]["action"][-1] == 16
    assert not train[1]["action_is_pad"].any()


@pytest.mark.parametrize("key", [ACTION_JOINT, ACTION_EE])
@pytest.mark.parametrize("group", list("ABCD"))
def test_loss_sampling_and_restore(tmp_path, key, group):
    torch.manual_seed(0)
    cfg = FlowDP3Config(
        ablation=group, action_key=key, down_dims=(16, 32, 64), num_points=512
    )
    policy = get_policy_class(cfg.type)(cfg)
    xyz = torch.randn(2, 2, 512, 3) * 0.05
    state = torch.randn(2, 2, 23)
    delta = xyz - state[..., None, 12:15]
    cloud = (
        xyz
        if group in "AC"
        else torch.cat([delta, delta.norm(dim=-1, keepdim=True)], dim=-1)
    )
    assert cfg.cloud_key == (CLOUD if group in "AC" else DISTANCE)
    batch = {
        STATE: state,
        cfg.cloud_key: cloud,
        "action": torch.randn(2, 16, cfg.action_dim),
        "action_is_pad": torch.zeros(2, 16, dtype=torch.bool),
    }
    optimizer = cfg.get_optimizer_preset().build(policy.get_optim_params())
    before = next(policy.cloud_encoder.parameters()).detach().clone()
    loss, parts = policy(batch)
    assert loss.item() == pytest.approx(
        parts["consistency_loss"] + cfg.alpha * parts["velocity_loss"]
    )
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters()
    )
    optimizer.step()
    assert not torch.equal(before, next(policy.cloud_encoder.parameters()))
    noise = torch.randn_like(batch["action"])
    chunk = policy.predict_action_chunk(batch, noise=noise)
    assert chunk.shape == (2, 8, cfg.action_dim)
    policy.save_pretrained(tmp_path)
    restored = type(policy).from_pretrained(tmp_path, strict=True)
    assert restored.config.pointcloud_contract == cfg.pointcloud_contract
    torch.testing.assert_close(restored.select_action(batch, noise=noise), chunk[:, 0])
    restored.reset()
    frame = {k: batch[k][:, 0] for k in cfg.input_features}
    current = {k: batch[k][:, 1] for k in cfg.input_features}
    restored.select_action(frame, noise=noise)
    # Force a replan with the second observation, keeping the first in history.
    restored.drop_queued_actions()
    torch.testing.assert_close(
        restored.select_action(current, noise=noise), chunk[:, 0]
    )
    restored.reset()
    assert not restored._previous


def test_paired_initialization_and_reference_sizes():
    shared = None
    for group, count in zip("ABCD", [164416, 164480, 198450, 198450], strict=True):
        torch.manual_seed(42)
        cfg = FlowDP3Config(ablation=group, down_dims=(8, 16, 32))
        policy = get_policy_class(cfg.type)(cfg, encoder_seed=43)
        assert sum(p.numel() for p in policy.cloud_encoder.parameters()) == count
        current = (
            policy.state_encoder.state_dict(),
            policy.model.state_dict(),
            torch.get_rng_state(),
        )
        if shared is not None:
            torch.testing.assert_close(current, shared, rtol=0, atol=0)
        shared = current


@pytest.mark.parametrize("group", ["A", "B"])
def test_ssg_readout_and_legacy_weights(tmp_path, group):
    cfg = FlowDP3Config(ablation=group, down_dims=(8, 16, 32))
    policy = get_policy_class(cfg.type)(cfg)
    enc = policy.cloud_encoder
    xyz = torch.randn(2, 512, 3) * 0.05
    cloud = (
        xyz if group == "A" else torch.cat((xyz, xyz.norm(dim=-1, keepdim=True)), -1)
    )
    result, debug = enc(cloud, return_debug=True)
    regions = enc.global_mlp(torch.cat((debug["U2"], debug["H2"]), -1))
    torch.testing.assert_close(result, enc.output_projection(regions.max(1).values))
    policy.save_pretrained(tmp_path)
    path = tmp_path / "model.safetensors"
    legacy = {k: v for k, v in load_file(path).items() if "global_mlp" not in k}
    save_file(legacy, path)
    with pytest.raises(ValueError, match="global_mlp"):
        type(policy).from_pretrained(tmp_path)


def test_c_uses_base_origin_and_d_uses_tcp():
    torch.manual_seed(42)
    c, d = [
        get_policy_class("flowdp3")(
            FlowDP3Config(ablation=g, down_dims=(8, 16, 32))
        ).cloud_encoder
        for g in "CD"
    ]
    d.load_state_dict(c.state_dict(), strict=True)
    xyz = torch.randn(2, 512, 3) * 0.05
    at_origin = torch.cat((xyz, xyz.norm(dim=-1, keepdim=True)), -1)
    torch.testing.assert_close(c(xyz), d(at_origin), atol=0, rtol=0)
    delta = xyz - torch.tensor([0.1, 0.0, 0.2])
    assert not torch.allclose(
        c(xyz), d(torch.cat((delta, delta.norm(dim=-1, keepdim=True)), -1))
    )


def test_padding_and_segment_edges():
    cfg = FlowDP3Config(down_dims=(8, 16, 32))
    model = get_policy_class(cfg.type)(cfg).model
    obs = torch.randn(4, 256)
    action = torch.randn(4, 16, 7)
    mask = torch.zeros(4, 16, dtype=torch.bool)
    mask[:, -3:] = True
    kwargs = {
        "noise": torch.randn_like(action),
        "time": torch.tensor([0.2, 0.499, 0.5, 0.999]),
    }
    a, _ = consistency_loss(model, cfg, obs, action, mask, **kwargs)
    b, _ = consistency_loss(
        model, cfg, obs, action.masked_fill(mask[..., None], 10000), mask, **kwargs
    )
    torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="no valid"):
        consistency_loss(model, cfg, obs, action, torch.ones_like(mask))
