"""Time spacing of absolute PiPER action targets, independent of the rollout clock."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


def _positive_int(name: str, value: int) -> None:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


@dataclass(frozen=True)
class ActionSampling:
    dataset_fps: int
    target_action_fps: int
    sampling_stride: int
    horizon: int
    n_obs_steps: int = 1

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            _positive_int(name, value)
        if self.n_obs_steps not in (1, 2):
            raise ValueError("expected one or two observations")
        if self.dataset_fps != self.target_action_fps * self.sampling_stride:
            raise ValueError(
                f"dataset_fps={self.dataset_fps} must equal target_action_fps={self.target_action_fps} "
                f"x sampling_stride={self.sampling_stride}. Only integer downsampling is supported."
            )

    @classmethod
    def resolve(
        cls,
        dataset_fps: int,
        horizon: int,
        *,
        target_action_fps: int | None = None,
        sampling_stride: int | str = "auto",
        n_obs_steps: int = 1,
    ) -> "ActionSampling":
        """An omitted sampling section preserves the original consecutive targets."""
        _positive_int("dataset_fps", dataset_fps)
        if target_action_fps is not None:
            _positive_int("target_action_fps", target_action_fps)
        if sampling_stride == "auto":
            target_action_fps = target_action_fps or dataset_fps
            if dataset_fps % target_action_fps:
                raise ValueError(
                    f"dataset_fps={dataset_fps}, target_action_fps={target_action_fps}, "
                    "sampling_stride=auto requires integer downsampling (no interpolation or upsampling)"
                )
            sampling_stride = dataset_fps // target_action_fps
        _positive_int("sampling_stride", sampling_stride)
        if target_action_fps is None:
            target_action_fps = dataset_fps // sampling_stride
        return cls(dataset_fps, target_action_fps, sampling_stride, horizon, n_obs_steps)

    @property
    def offsets(self) -> range:
        return range(0, self.horizon * self.sampling_stride, self.sampling_stride)

    @property
    def observation_offsets(self) -> range:
        return range((1 - self.n_obs_steps) * self.sampling_stride, 1, self.sampling_stride)

    @property
    def required_frames(self) -> int:
        return self.offsets[-1] - self.observation_offsets[0] + 1

    def metadata(self) -> dict:
        data = {"version": 1, **asdict(self), "action_offsets": list(self.offsets)}
        if self.n_obs_steps == 1:
            del data["n_obs_steps"]  # Preserve existing single-frame run and export files.
        else:
            data.update(version=2, observation_offsets=list(self.observation_offsets))
        return data

    @classmethod
    def from_metadata(cls, data: dict, horizon: int) -> "ActionSampling":
        """Check derived fields too, so a stale export cannot silently change the action clock."""
        if not isinstance(data, dict):
            raise ValueError("missing or invalid sampling metadata")
        sampling = cls(
            data.get("dataset_fps"),
            data.get("target_action_fps"),
            data.get("sampling_stride"),
            horizon,
            data.get("n_obs_steps", 1),
        )
        if (
            data != sampling.metadata()
            or type(data["version"]) is not int
            or type(data["horizon"]) is not int
            or any(type(i) is not int for i in data["action_offsets"])
            or any(type(i) is not int for i in data.get("observation_offsets", []))
        ):
            raise ValueError("sampling metadata differs from the expected version, horizon or action offsets")
        return sampling

    def check_recordings(self, manifest: dict) -> None:
        recordings = manifest.get("recordings", [])
        if not recordings:
            raise ValueError("missing PiPER recording metadata")
        for recording in recordings:
            fps = recording.get("config", {}).get("fps")
            if type(fps) is not int or fps != self.dataset_fps:
                raise ValueError(
                    f"recording {recording.get('episode_id')} fps={fps} differs from dataset_fps={self.dataset_fps}"
                )


def sampling_for_run(run: dict, horizon: int, task_directory: str) -> ActionSampling:
    """Pre-stride runs used consecutive targets. Require their original, verified dataset as evidence."""
    count = run.get("policy", {}).get("n_obs_steps", 1)
    if "sampling" in run:
        sampling = ActionSampling.from_metadata(run["sampling"], horizon)
        if sampling.n_obs_steps != count:
            raise ValueError("checkpoint n_obs_steps and sampling metadata disagree")
        return sampling
    if count != 1:
        raise ValueError("dual-frame checkpoint needs explicit observation and action offsets")
    if not run.get("datasets_root") or not run.get("manifest_sha256"):
        raise ValueError("legacy checkpoint lacks sampling metadata and original dataset evidence")
    meta = Path(run["datasets_root"]) / task_directory / "meta"
    try:
        data = (meta / "piper.json").read_bytes()
        info = json.loads((meta / "info.json").read_text())
    except FileNotFoundError as exc:
        raise ValueError(
            f"legacy checkpoint needs the original dataset to verify its sampling rate: {meta}"
        ) from exc
    if hashlib.sha256(data).hexdigest() != run["manifest_sha256"]:
        raise ValueError("legacy checkpoint dataset manifest differs from training")
    sampling = ActionSampling.resolve(info.get("fps"), horizon)
    sampling.check_recordings(json.loads(data))
    return sampling
