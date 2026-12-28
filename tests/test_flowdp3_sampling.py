"""Offline tests for the physical time represented by one FlowDP3 action step."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from lerobot.common.piper import ACTION_EE, ACTION_JOINT, CLOUD, DISTANCE, STATE
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.piper import PiperTrainingView, load_task, piper_features
from lerobot.datasets.piper.sampling import ActionSampling, sampling_for_run
from lerobot.datasets.piper.tasks import REAL_REPO_ID
from lerobot.policies import FlowDP3Config


@pytest.mark.parametrize(
    "fps,target,stride",
    [(10, 10, 1), (10, 5, 2), (30, 10, 3), (30, 15, 2), (50, 10, 5)],
)
def test_sampling_round_trip(fps, target, stride):
    plan = ActionSampling.resolve(fps, 16, target_action_fps=target)
    assert plan == ActionSampling.resolve(fps, 16, sampling_stride=stride)
    assert plan == ActionSampling.resolve(
        fps, 16, target_action_fps=target, sampling_stride=stride
    )
    assert plan.required_frames == 15 * stride + 1
    assert list(plan.offsets) == [i * stride for i in range(16)]
    assert plan == ActionSampling.from_metadata(
        json.loads(json.dumps(plan.metadata())), 16
    )


@pytest.mark.parametrize(
    "fps,target,stride",
    [
        (25, 10, "auto"),
        (10, 20, "auto"),
        (10, 10, 2),
        (10, 0, "auto"),
        (30, 10, 0),
        (10, 10, True),
        (10, 10.0, 1),
        (10, 10, "1"),
        (0, 10, "auto"),
        (30, None, 4),
        (30, 10, -3),
    ],
)
def test_invalid_rates_are_not_rounded(fps, target, stride):
    with pytest.raises(ValueError):
        ActionSampling.resolve(
            fps, 16, target_action_fps=target, sampling_stride=stride
        )


def test_sampling_defaults_and_metadata_integrity():
    defaults = yaml.safe_load(Path("configs/train/pick_place.yaml").read_text())
    assert ActionSampling.resolve(30, 16, **defaults["sampling"]).sampling_stride == 3
    assert ActionSampling.resolve(30, 16).sampling_stride == 1
    meta = ActionSampling.resolve(30, 16, target_action_fps=10).metadata()
    for change in (
        {"action_offsets": list(range(16))},
        {"version": 2},
        {"horizon": 8},
        {"sampling_stride": 1},
    ):
        with pytest.raises(ValueError):
            ActionSampling.from_metadata(meta | change, 16)
    with pytest.raises(ValueError, match="legacy checkpoint"):
        sampling_for_run({}, 16, "task")


@pytest.fixture(scope="module")
def dataset_30hz(tmp_path_factory):
    """Export numeric columns with known frame numbers and a gap between two segments."""
    root = tmp_path_factory.mktemp("sample30")
    task, _ = load_task(0)
    schema = piper_features(640, 480, 512)
    features = {k: schema[k] for k in (CLOUD, DISTANCE, STATE, ACTION_JOINT, ACTION_EE)}
    for name in ("recording_index", "original_frame_index", "planned_ns"):
        features["aux." + name] = {"dtype": "int64", "shape": (1,), "names": None}
    dataset = LeRobotDataset.create(
        repo_id=REAL_REPO_ID,
        root=root / task.directory,
        features=features,
        fps=30,
        use_videos=False,
        video_backend="pyav",
    )
    segments = []
    try:
        for rec, first, length in ((0, 0, 45), (0, 46, 47), (1, 0, 46)):
            segments.append({"recording_index": rec, "first": first, "length": length})
            for i in range(first, first + length):
                frame = {
                    k: np.zeros(v["shape"], v["dtype"]) for k, v in features.items()
                }
                for key in (STATE, ACTION_JOINT, ACTION_EE):
                    frame[key][0] = rec * 1000 + i
                frame["aux.recording_index"][0] = rec
                frame["aux.original_frame_index"][0] = i
                frame["aux.planned_ns"][0] = 10**15 + round(i * 1e9 / 30)
                dataset.add_frame(frame | {"task": task.description})
            dataset.save_episode()
    finally:
        dataset.finalize()
    manifest = {
        "task_id": task.task_id,
        "task_name": task.name,
        "task": task.description,
        "version": "v1_observed",
        "synthetic": False,
        "segments": segments,
        "recordings": [
            {"episode_id": name, "config": {"fps": 30}} for name in ("one", "two")
        ],
    }
    (root / task.directory / "meta/piper.json").write_text(json.dumps(manifest))
    return root


@pytest.mark.parametrize("label", [ACTION_JOINT, ACTION_EE])
@pytest.mark.parametrize("group", list("ABCD"))
def test_every_anchor_and_both_readers_use_the_same_stride(dataset_30hz, group, label):
    cfg = FlowDP3Config(ablation=group, action_key=label, num_points=512)
    view = PiperTrainingView.from_task_id(
        0, cfg, datasets_root=dataset_30hz, target_action_fps=10
    )
    train, val = view.split_windows({"two"})
    assert train.starts == [45, 46] and val.starts == [92]
    assert (train.skipped_segments, val.skipped_segments) == (1, 0)
    assert view[0]["action_is_pad"].tolist() == [False] * 15 + [True]
    for windows, first in ((train, 46), (val, 1000)):
        for i, start in enumerate(windows.starts):
            sample = windows[i]
            assert sample[STATE].shape == (1, 23) and sample[STATE][0, 0] == first + i
            assert sample[cfg.cloud_key].shape == (
                1,
                *cfg.input_features[cfg.cloud_key].shape,
            )
            assert sample["action"].shape == (16, cfg.action_dim)
            assert not sample["action_is_pad"].any()
            assert torch.equal(sample["action"], view[start]["action"])
            assert torch.equal(sample["action"][:, 0], first + i + 3 * torch.arange(16))
    stats = train.fit_stats()
    used = torch.tensor([46 + i + 3 * j for i in range(2) for j in range(16)]).float()
    assert stats[STATE]["mean"][0] == 46.5
    assert stats["action"]["mean"][0] == used.mean()
    assert stats["action"]["std"][0] == used.std(correction=0)


def test_dual_requires_history_on_action_clock(dataset_30hz):
    view = PiperTrainingView.from_task_id(
        0,
        FlowDP3Config(n_obs_steps=2, num_points=512),
        datasets_root=dataset_30hz,
        target_action_fps=10,
    )
    plan = view.sampling
    assert list(plan.observation_offsets) == [-3, 0] and plan.required_frames == 49
    assert plan == ActionSampling.from_metadata(plan.metadata(), 16)
    assert view[48][STATE][:, 0].tolist() == [46, 49]
    with pytest.raises(ValueError, match="49 consecutive frames"):
        view.split_windows({"two"})
    with pytest.raises(ValueError, match="sampling metadata"):
        ActionSampling.from_metadata(
            plan.metadata() | {"observation_offsets": [-1, 0]}, 16
        )
    with pytest.raises(ValueError, match="n_obs_steps"):
        sampling_for_run(
            {
                "policy": {"n_obs_steps": 2},
                "sampling": ActionSampling.resolve(10, 16).metadata(),
            },
            16,
            "",
        )


def test_short_and_inconsistent_segments(dataset_30hz):
    cfg = FlowDP3Config(ablation="A", num_points=512)
    view = PiperTrainingView.from_task_id(
        0, cfg, datasets_root=dataset_30hz, target_action_fps=5
    )
    with pytest.raises(
        ValueError, match="91 consecutive frames.*train=47, validation=46"
    ):
        view.split_windows({"two"})
    with pytest.raises(ValueError, match="differs from dataset_fps"):
        view.sampling.check_recordings({"recordings": [{"config": {"fps": 10}}]})
    # Two consecutive samples are available on both sides of a missing slot.
    # Even if that slot would not be a target, the window cannot bridge it.
    view = PiperTrainingView.from_task_id(
        0, cfg, datasets_root=dataset_30hz, target_action_fps=10
    )
    source = view.dataset.hf_dataset
    times = np.array(source["aux.planned_ns"], dtype=np.int64).reshape(-1, 1)
    times[47] += 1_000_000
    bad = source.remove_columns("aux.planned_ns").add_column(
        "aux.planned_ns", times.tolist()
    )
    view.dataset.reader.hf_dataset = bad
    with pytest.raises(ValueError, match="planned timestamps"):
        view.split_windows({"two"})
