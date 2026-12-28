"""Hardware-free regression tests for the Songling PiPER v0.1 dataset and encoders."""

from dataclasses import replace
from pathlib import Path

import draccus
import numpy as np
import pytest
import torch
from lerobot.cameras.realsense.rgbd_snapshot import mock_snapshot
from lerobot.common.piper import (
    ACTION_EE,
    ACTION_JOINT,
    CLOUD,
    DISTANCE,
    STATE,
    STATE_NAMES,
    build_actions,
    build_state,
)
from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
from lerobot.datasets.piper import PiperTrainingView, build_frame
from lerobot.datasets.piper.recorder import MockTask, record_mock
from lerobot.policies import FlowDP3Config, get_policy_class, make_pre_post_processors
from lerobot.processor.piper_geometry import farthest_points
from lerobot.robots import RobotConfig, make_robot_from_config
from lerobot.robots.piper import PiperConfig
from lerobot.robots.piper.piper import mock_pose
from lerobot.scripts.piper_smoke_test import verify
from torch.utils.data import DataLoader

CONFIG = Path(__file__).resolve().parents[1] / "configs/task/pick_place.yaml"


@pytest.fixture(scope="module")
def task():
    return MockTask.load(CONFIG)


@pytest.fixture(scope="module")
def episodes(task, tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic") / "data"
    record_mock(root, task, frames=3, episodes=3)
    return root


def test_state_and_targets():
    q = np.arange(6, dtype=np.float32) * 0.2
    dq = np.arange(6, dtype=np.float32) * -0.5
    pose = mock_pose(q)
    state = build_state(q, dq, pose, 0.02, 0.3)
    assert state.dtype == np.float32 and state.shape == (23,)
    assert len(STATE_NAMES) == 23 and STATE_NAMES[12:15] == ("tcp_x", "tcp_y", "tcp_z")
    np.testing.assert_allclose(state, np.r_[q, dq, pose, 0.02, 0.3])
    targets = build_actions(q + 0.1, 0.01, mock_pose)
    np.testing.assert_array_equal(targets[ACTION_JOINT][:6], q + 0.1)
    np.testing.assert_array_equal(
        targets[ACTION_EE][:9], mock_pose(targets[ACTION_JOINT][:6])
    )
    assert targets[ACTION_EE][-1] == targets[ACTION_JOINT][-1] != state[21]
    with pytest.raises(ValueError, match="Rot6D"):
        build_state(q, dq, np.zeros(9), 0, 0)
    with pytest.raises(ValueError, match="finite"):
        build_state(q, dq, pose, 0, np.nan)
    with pytest.raises(ValueError):
        build_actions(q, -1, mock_pose)


def test_offline_only():
    assert RobotConfig.get_choice_class("piper") is PiperConfig
    with pytest.raises(ValueError, match="offline"):
        PiperConfig(mode="real")
    robot = make_robot_from_config(PiperConfig())
    with pytest.raises(RuntimeError):
        robot.sample(0)
    with robot:
        assert len(robot.get_observation()) == 23
        with pytest.raises(PermissionError):
            robot.send_action({})
    assert not robot.is_connected


def test_geometry_and_sync(task):
    pipeline = task.geometry()
    snapshot = mock_snapshot(0, 640, 480)
    with make_robot_from_config(task.robot) as robot:
        sample = robot.sample(0)
    frame = build_frame(snapshot, sample, pipeline, 10, task.task)
    xyz = frame[CLOUD]
    assert xyz.shape == (2048, 3) and np.unique(xyz, axis=0).shape == xyz.shape
    assert (xyz >= pipeline.lower).all() and (xyz <= pipeline.upper).all()
    np.testing.assert_allclose(xyz[:, 2].min(), 0, atol=1e-6)
    np.testing.assert_allclose(xyz[:, 2].max(), 0.05, atol=1e-6)
    np.testing.assert_array_equal(xyz, pipeline(snapshot.depth, np.array([0, 0, 0]))[0])
    np.testing.assert_allclose(frame[DISTANCE][:, :3], xyz - sample.state[12:15])
    np.testing.assert_allclose(
        frame[DISTANCE][:, 3], np.linalg.norm(xyz - sample.state[12:15], axis=1)
    )
    with pytest.raises(ValueError, match="synchronization"):
        build_frame(
            snapshot, replace(sample, target_ns=10_000_001), pipeline, 10, task.task
        )
    with pytest.raises(ValueError, match="need 2048"):
        pipeline(np.zeros_like(snapshot.depth), sample.state[12:15])
    with pytest.raises(ValueError, match="distinct"):
        farthest_points(np.ones((512, 3)), 512)
    invalid = task.camera | {"base_from_depth": np.diag([-1, 1, 1, 1])}
    with pytest.raises(ValueError, match="rigid"):
        replace(task, camera=invalid).geometry()


def test_fps_preserves_original_sampling_order():
    # Include symmetric ties as well as a full, non-contiguous camera-sized input.
    grid = np.indices((4, 4, 4), dtype=np.float32).reshape(3, -1).T
    points = np.random.default_rng(3).random((6200, 4), dtype=np.float32)[:, :3]
    for cloud, count in ((grid, len(grid)), (points, 2048)):
        nearest = np.full(len(cloud), np.inf, dtype=np.float32)
        index = np.linalg.norm(cloud - cloud.mean(axis=0), axis=1).argmax()
        expected = []
        for _ in range(count):
            expected.append(index)
            delta = cloud - cloud[index]
            nearest = np.minimum(nearest, np.einsum("ij,ij->i", delta, delta))
            index = nearest.argmax()
        np.testing.assert_array_equal(farthest_points(cloud, count), cloud[expected])
        if count == 2048:
            np.testing.assert_array_equal(
                farthest_points(cloud, 512), cloud[expected[:512]]
            )


def test_fixed_state_and_factory(tmp_path):
    cfg = draccus.decode(PreTrainedConfig, {"type": "flowdp3", "action_key": ACTION_EE})
    assert cfg.observation_delta_indices == [0]
    assert cfg.action_delta_indices == list(range(16))
    pair = FlowDP3Config(n_obs_steps=2)
    assert pair.observation_delta_indices == [-1, 0]
    assert pair.action_delta_indices == list(range(16))
    with pytest.raises(ValueError, match="n_obs_steps"):
        FlowDP3Config(n_obs_steps=3)
    assert cfg.input_features[STATE].shape == (23,) and cfg.action_dim == 10
    assert cfg.input_features[DISTANCE].shape == (2048, 4)
    legacy = FlowDP3Config(num_points=512)
    assert FlowDP3Config(input_features=legacy.input_features).num_points == 512
    with pytest.raises(ValueError, match="512 or 2048"):
        FlowDP3Config(num_points=1024)
    with pytest.raises(ValueError, match="S4"):
        FlowDP3Config(num_points=2048, input_features=legacy.input_features)
    cfg.save_pretrained(tmp_path)
    assert FlowDP3Config.from_pretrained(tmp_path) == replace(
        cfg, pretrained_path=tmp_path
    )
    with pytest.raises(ValueError, match="S4"):
        FlowDP3Config(input_features={STATE: PolicyFeature(FeatureType.STATE, (16,))})
    with pytest.raises(ValueError):
        FlowDP3Config(action_key="action")
    with pytest.raises(ValueError, match="metres"):
        FlowDP3Config(normalization_mapping={"ENV": "MEAN_STD"})


def test_rgbd_and_action_round_trip(task, tmp_path):
    root = tmp_path / "mock"
    record_mock(root, task, frames=16)
    verify(root, task, 16)
    with pytest.raises(FileExistsError):
        record_mock(root, task, frames=4)


@pytest.mark.parametrize("label,dim", [(ACTION_JOINT, 7), (ACTION_EE, 10)])
def test_windows_do_not_cross_episodes(episodes, label, dim):
    view = PiperTrainingView(episodes, FlowDP3Config(action_key=label))
    assert len(view) == 9
    assert set(view.meta.features) == {STATE, DISTANCE, "action"}
    assert {ACTION_JOINT, ACTION_EE} <= set(view.dataset.meta.features)
    assert view.dataset.meta.features[STATE]["names"] == list(STATE_NAMES)
    assert set(view.stats) == {STATE, "action"} and view.stats["action"][
        "mean"
    ].shape == (dim,)
    assert view.dataset.meta.stats[DISTANCE]["mean"].shape == (4,)
    assert set(view[0]) == {
        STATE,
        DISTANCE,
        "action",
        STATE + "_is_pad",
        DISTANCE + "_is_pad",
        "action_is_pad",
    }
    for start in (0, 3, 6):
        first, last = view[start], view[start + 2]
        assert first[STATE + "_is_pad"].tolist() == [False]
        assert first[STATE].shape == (1, 23)
        assert first["action_is_pad"].tolist() == [False] * 3 + [True] * 13
        assert last["action_is_pad"].tolist() == [False] + [True] * 15
        torch.testing.assert_close(last["action"][-1], last["action"][0])
        assert last["action"].shape == (16, dim)


@pytest.mark.parametrize("variant", ["A", "B", "C", "D"])
def test_encoder_contracts(episodes, variant):
    cfg = FlowDP3Config(ablation=variant, down_dims=(16, 32, 64))
    view = PiperTrainingView(episodes, cfg)
    batch = next(iter(DataLoader(view, batch_size=2)))
    policy = get_policy_class(cfg.type)(cfg).eval()
    pre, post = make_pre_post_processors(cfg, dataset_stats=view.stats)
    inputs = pre(batch)
    policy.validate_batch(inputs)
    with torch.no_grad():
        output = policy.encode_observation(inputs)
    assert output.shape == (2, 128) and torch.isfinite(output).all()
    torch.testing.assert_close(inputs[cfg.cloud_key], batch[cfg.cloud_key])
    torch.testing.assert_close(
        post(inputs["action"]), batch["action"], atol=1e-5, rtol=1e-5
    )
    with pytest.raises(ValueError, match="action"):
        policy.validate_batch(inputs | {"action": torch.zeros(2, 16, 10)})
    loss, _ = policy(inputs)
    assert torch.isfinite(loss)
    assert policy.predict_action_chunk(inputs).shape == (2, 16, 7)
