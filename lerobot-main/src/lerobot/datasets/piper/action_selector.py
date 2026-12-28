"""Select one label and matching statistics before LeRobot's policy processor."""

import json
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset

from lerobot.common.piper import ACTION_NAMES, CLOUD, DISTANCE, JOINTS, STATE, STATE_NAMES
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.flowdp3 import FlowDP3Config

from .sampling import ActionSampling
from .tasks import DATASETS_ROOT, DEFAULT_TASKS, REAL_REPO_ID, load_task


class PiperTrainingView(Dataset):
    @classmethod
    def from_task_id(
        cls,
        task_id: int,
        config: FlowDP3Config,
        *,
        datasets_root: Path = DATASETS_ROOT,
        tasks_file: Path = DEFAULT_TASKS,
        target_action_fps: int | None = None,
        sampling_stride: int | str = "auto",
    ) -> "PiperTrainingView":
        """Open one exported project task without adding its ID to the model inputs."""
        task, _ = load_task(task_id, tasks_file)
        root = datasets_root / task.directory
        manifest = json.loads((root / "meta/piper.json").read_text())
        if (manifest.get("task_id"), manifest.get("task_name"), manifest.get("task")) != (
            task.task_id,
            task.name,
            task.description,
        ):
            raise ValueError(f"dataset task differs from task configuration in {root}")
        view = cls(
            root,
            config,
            repo_id=REAL_REPO_ID,
            target_action_fps=target_action_fps,
            sampling_stride=sampling_stride,
        )
        view.sampling.check_recordings(manifest)
        return view

    def __init__(
        self,
        root: Path,
        config: FlowDP3Config,
        repo_id: str = "songling/piper_mock",
        *,
        target_action_fps: int | None = None,
        sampling_stride: int | str = "auto",
    ):
        config.validate_features()
        if not (root / "meta/info.json").is_file():
            raise FileNotFoundError(f"expected a local LeRobot dataset in {root}")
        meta = LeRobotDatasetMetadata(repo_id, root=root)
        self.sampling = ActionSampling.resolve(
            meta.fps,
            config.horizon,
            target_action_fps=target_action_fps,
            sampling_stride=sampling_stride,
            n_obs_steps=config.n_obs_steps,
        )
        self.action_key = config.action_key
        self.joint_mode = config.joint_mode
        self.cloud_key = config.cloud_key
        for name, feature in {
            **config.input_features,
            self.action_key: config.output_features["action"],
        }.items():
            if (
                name not in meta.features
                or tuple(meta.features[name]["shape"]) != feature.shape
                or meta.features[name]["dtype"] != "float32"
            ):
                raise ValueError(f"incompatible field {name} in {root}")
        for key, names in {STATE: STATE_NAMES, self.action_key: ACTION_NAMES[self.action_key]}.items():
            if meta.features[key]["names"] != list(names):
                raise ValueError(f"unexpected column order for {key} in {root}")
        obs_times = [idx / meta.fps for idx in self.sampling.observation_offsets]
        action_times = [idx / meta.fps for idx in self.sampling.offsets]
        self.dataset = LeRobotDataset(
            repo_id,
            root=root,
            video_backend="pyav",
            delta_timestamps={
                STATE: obs_times,
                self.cloud_key: obs_times,
                self.action_key: action_times,
            },
        )
        # This metadata instance belongs only to the view. Keep the full schema on
        # self.dataset.meta and on disk so both labels remain available for replay.
        self.names = {STATE: STATE, self.cloud_key: self.cloud_key, "action": self.action_key}
        meta.info.features = {dest: meta.features[src] for dest, src in self.names.items()}
        # Per-frame absolute statistics cannot describe a window-relative label.
        meta.stats = {STATE: meta.stats[STATE], "action": meta.stats[self.action_key]}
        if self.joint_mode == "relative":
            del meta.stats["action"]
        self.meta = meta

    @property
    def stats(self) -> dict:
        if self.joint_mode == "relative":
            raise ValueError("relative J7 statistics require split_windows() and training.fit_stats()")
        return self.meta.stats

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        item = self.dataset[index]
        return {
            dest + suffix: item[src + suffix]
            for dest, src in self.names.items()
            for suffix in ("", "_is_pad")
        }

    def split_windows(self, val_recordings: set[str]) -> tuple["PiperWindows", "PiperWindows"]:
        """Keep all segments of each original recording on the same side of the split."""
        manifest = json.loads((self.dataset.root / "meta/piper.json").read_text())
        names = [r["episode_id"] for r in manifest["recordings"]]
        if manifest["version"] != "v1_observed" or manifest["synthetic"]:
            raise ValueError("expected observed real demonstrations")
        if not val_recordings or not val_recordings < set(names):
            raise ValueError(f"select a nonempty validation subset of {names}")
        # Project only numeric columns before any image decoding or temporal slicing.
        keys = [
            *self.names.values(),
            "episode_index",
            "aux.recording_index",
            "aux.original_frame_index",
            "aux.planned_ns",
        ]
        raw = self.dataset.hf_dataset.select_columns(keys).with_format("torch")[:]
        data = {dest: raw[src].float() for dest, src in self.names.items()}
        self._check_geometry(data)
        starts = ([], [])
        longest = [0, 0]
        skipped = [0, 0]
        required = self.sampling.required_frames
        offset = 0
        for episode, part in enumerate(manifest["segments"]):
            recording = part["recording_index"]
            n = part["length"]
            rows = slice(offset, offset + n)
            if (
                not (raw["episode_index"][rows] == episode).all()
                or not (raw["aux.recording_index"][rows] == recording).all()
                or not torch.equal(
                    raw["aux.original_frame_index"][rows].flatten(),
                    torch.arange(part["first"], part["first"] + n),
                )
            ):
                raise ValueError("segment metadata differs from exported frame order")
            # Check every raw slot, including rows skipped by the stride. A rounded
            # nanosecond grid (e.g. 30 Hz) can alternate between two adjacent periods.
            intervals = raw["aux.planned_ns"][rows].flatten().diff()
            fps = self.sampling.dataset_fps
            if ((intervals * fps - 1_000_000_000).abs() > fps).any():
                raise ValueError(f"segment {episode} planned timestamps disagree with dataset_fps={fps}")
            split = int(names[recording] in val_recordings)
            longest[split] = max(longest[split], n)
            skipped[split] += int(n < required)
            # Starts always index the current observation and action zero. Never cross a segment.
            first = offset - self.sampling.observation_offsets[0]
            starts[split].extend(range(first, first + n - required + 1))
            offset += n
        if offset != len(self):
            raise ValueError("segment lengths differ from exported dataset length")
        if not all(starts):
            raise ValueError(
                f"need at least {required} consecutive frames per split for horizon={self.sampling.horizon}, "
                f"sampling_stride={self.sampling.sampling_stride}. Longest segments: "
                f"train={longest[0]}, validation={longest[1]}"
            )

        def windows(split: int) -> "PiperWindows":
            return PiperWindows(
                data,
                starts[split],
                self.sampling.offsets,
                skipped[split],
                joint_mode=self.joint_mode,
                observation_offsets=self.sampling.observation_offsets,
            )

        return windows(0), windows(1)

    def _check_geometry(self, data: dict[str, Tensor]) -> None:
        """Audit cached vectors before state normalization, without retaining a second cloud."""
        if self.cloud_key == DISTANCE:
            xyz = self.dataset.hf_dataset.select_columns([CLOUD]).with_format("torch")
        for start in range(0, len(self), 256):
            rows = slice(start, start + 256)
            cloud = data[self.cloud_key][rows]
            if not torch.isfinite(cloud).all():
                raise ValueError(f"nonfinite {self.cloud_key} in batch starting at frame {start}")
            if self.cloud_key == DISTANCE:
                points = xyz[rows][CLOUD]
                tcp = data[STATE][rows, None, 12:15]
                delta, distance = cloud[..., :3], cloud[..., 3]
                if (
                    points.shape != delta.shape
                    or (distance < 0).any()
                    or not torch.allclose(delta, points - tcp, atol=1e-5, rtol=0)
                    or not torch.allclose(distance, delta.norm(dim=-1), atol=1e-5, rtol=0)
                ):
                    raise ValueError(
                        f"inconsistent XYZ, TCP or vector distance in batch starting at frame {start}"
                    )


class PiperWindows(Dataset):
    """An unpadded history ending at each current-frame action anchor."""

    def __init__(
        self,
        data: dict[str, Tensor],
        starts: list[int],
        action_offsets: range = range(16),
        skipped_segments: int = 0,
        *,
        joint_mode: str = "absolute",
        observation_offsets: range = range(1),
    ):
        self.data = data
        self.starts = starts
        self.action_offsets = action_offsets
        self.observation_offsets = observation_offsets
        if observation_offsets[-1] != 0 or (starts and min(starts) + observation_offsets[0] < 0):
            raise ValueError("observation history must end at the current slot and stay in bounds")
        self.skipped_segments = skipped_segments
        self.joint_mode = joint_mode

    def fit_stats(self) -> dict[str, dict[str, Tensor]]:
        stats = {}
        starts = torch.tensor(self.starts)
        for key, offsets in ((STATE, self.observation_offsets), ("action", self.action_offsets)):
            rows = starts[:, None] + torch.tensor(offsets)
            values = self.data[key][rows.unique()]
            stats[key] = {"mean": values.mean(0), "std": values.std(0, correction=0).clamp_min(1e-6)}
            if key == "action" and self.joint_mode == "relative":
                # The same target has different offsets in overlapping windows.
                # Keep the original unique-frame statistics for state and gripper.
                n = len(JOINTS)
                delta = self.data[key][rows, :n] - self.data[STATE][starts, None, :n]
                stats[key]["mean"][:n] = delta.mean((0, 1))
                stats[key]["std"][:n] = delta.std((0, 1), correction=0).clamp_min(1e-6)
        return stats

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        start = self.starts[index]
        offsets = self.action_offsets
        actions = slice(start, start + offsets[-1] + 1, offsets.step)
        history = slice(start + self.observation_offsets[0], start + 1, self.observation_offsets.step)
        return {
            key: values[actions] if key == "action" else values[history] for key, values in self.data.items()
        } | {"action_is_pad": torch.zeros(len(offsets), dtype=torch.bool)}
