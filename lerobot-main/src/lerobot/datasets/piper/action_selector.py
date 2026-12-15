"""Select one label and matching statistics before LeRobot's policy processor."""

from pathlib import Path

from torch.utils.data import Dataset

from lerobot.common.piper import ACTION_NAMES, STATE, STATE_NAMES
from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.policies.flowdp3 import FlowDP3Config


class PiperTrainingView(Dataset):
    def __init__(self, root: Path, config: FlowDP3Config, repo_id: str = "songling/piper_mock"):
        config.validate_features()
        if not (root / "meta/info.json").is_file():
            raise FileNotFoundError(f"expected a local LeRobot dataset in {root}")
        meta = LeRobotDatasetMetadata(repo_id, root=root)
        self.action_key = config.action_key
        self.cloud_key = config.cloud_key
        for name, feature in {
            **config.input_features,
            self.action_key: config.output_features["action"],
        }.items():
            if (
                tuple(meta.features[name]["shape"]) != feature.shape
                or meta.features[name]["dtype"] != "float32"
            ):
                raise ValueError(f"incompatible field {name} in {root}")
        for key, names in {STATE: STATE_NAMES, self.action_key: ACTION_NAMES[self.action_key]}.items():
            if meta.features[key]["names"] != list(names):
                raise ValueError(f"unexpected column order for {key} in {root}")
        obs_times = [idx / meta.fps for idx in config.observation_delta_indices]
        action_times = [idx / meta.fps for idx in config.action_delta_indices]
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
        meta.stats = {STATE: meta.stats[STATE], "action": meta.stats[self.action_key]}
        self.meta = meta

    @property
    def stats(self) -> dict:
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
