"""Hardware-free regression checks for the exact SyncInferenceEngine path used by PiPER."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lerobot.common.piper import (
    ACTION_JOINT,
    ACTION_NAMES,
    DISTANCE,
    STATE,
    PiperObservationWindow,
)
from lerobot.inference import SyncInferenceEngine
from lerobot.policies import FlowDP3Config, get_policy_class, make_pre_post_processors
from lerobot.processor import bind_relative_anchor
from lerobot.processor.piper_geometry.observation import Observation
from lerobot.rollout.strategies.piper_shadow import (
    _validate_statistics,
    decode_prediction,
)
from safetensors.torch import save_file


def sample(slot, offset=0.0):
    xyz = np.random.default_rng(slot).normal(0, 0.05, (512, 3)).astype(np.float32)
    vectors = np.column_stack([xyz, np.linalg.norm(xyz, axis=-1)])
    return Observation(
        {"planned_ns": slot * 100_000_000},
        state=np.full(23, offset, np.float32),
        vectors=vectors,
    )


def test_observation_is_one_current_frame():
    obs = sample(2, 2).inputs()
    assert obs[STATE].shape == (23,) and obs[DISTANCE].shape == (512, 4)
    with pytest.raises(ValueError, match="incomplete"):
        Observation({"planned_ns": 0}).inputs()


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("joint_mode", ["absolute", "relative"])
def test_sync_engine_uses_one_draw_per_eight_steps(joint_mode, steps):
    cfg = FlowDP3Config(
        joint_mode=joint_mode,
        n_obs_steps=steps,
        num_points=512,
        down_dims=(16, 32, 64),
        num_inference_steps=1,
    )
    policy = get_policy_class("flowdp3")(cfg).eval()
    stats = {
        key: {"mean": torch.full((n,), 0.1), "std": torch.full((n,), 0.5)}
        for key, n in ((STATE, 23), ("action", 7))
    }
    pre, post = make_pre_post_processors(policy_cfg=cfg, dataset_stats=stats)
    bind_relative_anchor(policy, pre)
    engine = SyncInferenceEngine(
        policy,
        pre,
        post,
        {},
        list(ACTION_NAMES[ACTION_JOINT]),
        "pick_place",
        "cpu",
        "piper_observer",
    )
    engine.reset()
    history = PiperObservationWindow(steps, 100_000_000)

    def slot(i):
        return history.push(sample(i, i).inputs(), i * 100_000_000, i * 100_000_000)

    if steps == 2:
        assert slot(0) is None
    obs = slot(1)
    with torch.inference_mode():
        torch.manual_seed(23)
        first = engine.get_action(obs)
        actual = post(policy.last_action_chunk)
        torch.manual_seed(23)
        inputs = pre(
            {k: torch.from_numpy(obs[k]).unsqueeze(0) for k in (STATE, DISTANCE)}
        )
        expected = post(policy.predict_action_chunk(inputs)[:, :8])
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(first, actual[0, 0])
    workspace = SimpleNamespace(target_pose=lambda q: q)
    actions, xyz = decode_prediction(first, actual, workspace)
    assert actions.shape == (8, 7) and xyz.shape == (8, 3)
    with pytest.raises(ValueError):
        decode_prediction(first + 1, actual, workspace)
    with torch.inference_mode():
        for i in range(1, 8):
            obs = slot(i + 1)
            step = engine.get_action(obs)
            assert policy.action_index == i and policy.count_queued_actions() == 7 - i
            torch.testing.assert_close(step, actual[0, i])
            decode_prediction(step, actual, workspace, i)
        old_chunk = policy.last_action_chunk
        engine.get_action(slot(9))
        assert policy.action_index == 0 and policy.count_queued_actions() == 7
        assert policy.last_action_chunk is not old_chunk
    engine.reset()
    assert policy.last_action_chunk is None and not policy.count_queued_actions()


def test_relative_checkpoint_validates_conversion_before_hardware(tmp_path):
    stats = {
        key: {"mean": torch.zeros(n), "std": torch.ones(n)}
        for key, n in ((STATE, 23), ("action", 7))
    }
    cfg = FlowDP3Config(joint_mode="relative")
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    _validate_statistics(tmp_path, "relative")
    with pytest.raises(ValueError, match="absolute J7"):
        _validate_statistics(tmp_path, "absolute")
    path = tmp_path / "policy_preprocessor.json"
    obj = json.loads(path.read_text())
    steps = obj["steps"]
    steps[-2], steps[-1] = steps[-1], steps[-2]
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="order"):
        _validate_statistics(tmp_path, "relative")
    steps[-1]["config"]["exclude_joints"] = []
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="gripper_width"):
        _validate_statistics(tmp_path, "relative")
    steps.pop()
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="requires relative_actions_processor"):
        _validate_statistics(tmp_path, "relative")


def test_checkpoint_rejects_mismatched_action_statistics(tmp_path):
    stats = {
        f"{key}.{name}": torch.full((n,), fill)
        for key, n in ((STATE, 23), ("action", 7))
        for name, fill in (("mean", 0.0), ("std", 1.0))
    }
    for kind, step in (
        ("pre", "normalizer_processor"),
        ("post", "unnormalizer_processor"),
    ):
        f = f"{kind}.safetensors"
        save_file(stats, tmp_path / f)
        (tmp_path / f"policy_{kind}processor.json").write_text(
            json.dumps({"steps": [{"registry_name": step, "state_file": f}]})
        )
    _validate_statistics(tmp_path)
    stats["action.std"][0] = 0.3
    save_file(stats, tmp_path / "post.safetensors")
    with pytest.raises(ValueError, match="mismatched action.std"):
        _validate_statistics(tmp_path)


def test_camera_observation_error_does_not_reuse_feedback():
    from lerobot.processor.piper_geometry.observation import build_observation

    missing = build_observation(0, None, [], None, 10)
    assert missing.metrics["error"] == "missing_frameset" and missing.state is None
    capture = SimpleNamespace(
        snapshot=SimpleNamespace(rgb_ns=1, depth_ns=1), metadata={"received_ns": 2}
    )
    sample = build_observation(1, capture, [], SimpleNamespace(tool=None), 10)
    assert sample.metrics["error"] == "feedback_unbracketed" and sample.vectors is None
