"""LeRobot interface for the PiPER observation encoder and its two training views."""

from dataclasses import dataclass, field
from math import isfinite

from lerobot.common.piper import (
    ACTION_JOINT,
    ACTION_NAMES,
    CLOUD,
    DISTANCE,
    POINTS,
    STATE,
    STATE_NAMES,
    check_point_count,
)
from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import AdamWConfig
from lerobot.policies.rtc import RTCConfig

_ABLATIONS = {
    "A": (CLOUD, "pointnetpp"),
    "B": (DISTANCE, "pointnetpp"),
    "C": (CLOUD, "ee_relation_pointnetpp"),
    "D": (DISTANCE, "ee_relation_pointnetpp"),
}


@PreTrainedConfig.register_subclass("flowdp3")
@dataclass
class FlowDP3Config(PreTrainedConfig):
    action_key: str = ACTION_JOINT
    # Legacy J7 checkpoints store absolute joint targets. The gripper is always absolute.
    joint_mode: str = "absolute"
    ablation: str = "D"
    num_points: int | None = None
    # Retain the legacy defaults for checkpoints. New runs use configs/train/pick_place.yaml.
    n_obs_steps: int = 1
    d_sa_centers: tuple[int, int] = (128, 32)
    rtc_config: RTCConfig | None = None
    horizon: int = 16
    n_action_steps: int = 8
    radius1: float = 0.04
    radius2: float = 0.10
    down_dims: tuple[int, ...] = (512, 1024, 2048)
    fm_eps: float = 0.01
    fm_time_scale: float = 100.0
    num_segments: int = 2
    delta: float = 0.01
    alpha: float = 1e-5
    num_inference_steps: int = 10
    device: str | None = "cpu"
    push_to_hub: bool = False
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "STATE": NormalizationMode.MEAN_STD,
            "ENV": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if len(self.down_dims) != 3 or any(d <= 0 or d % 8 for d in self.down_dims):
            raise ValueError("expected three positive U-Net widths divisible by eight")
        if not (
            0 < self.fm_eps < 1
            and 0 < self.delta < 1
            and self.num_segments >= 1
            and self.num_inference_steps >= 1
            and self.fm_time_scale > 0
            and self.alpha >= 0
            and isfinite(self.fm_time_scale)
            and isfinite(self.alpha)
        ):
            raise ValueError("invalid flow parameters")
        if self.ablation not in _ABLATIONS or self.action_key not in ACTION_NAMES:
            raise ValueError("expected ablation A/B/C/D and action_joint or action_ee")
        if self.joint_mode not in ("absolute", "relative"):
            raise ValueError("joint_mode must be absolute or relative")
        if self.joint_mode == "relative" and self.action_key != ACTION_JOINT:
            raise ValueError("relative joint_mode requires action_joint")
        if type(self.n_obs_steps) is not int or self.n_obs_steps not in (1, 2):
            raise ValueError("FlowDP3 requires n_obs_steps=1 or 2")
        if (self.horizon, self.n_action_steps) != (16, 8):
            raise ValueError("FlowDP3 requires horizon=16 and n_action_steps=8")
        if not all(isfinite(r) and r > 0 for r in (self.radius1, self.radius2)):
            raise ValueError("point grouping radii must be positive and finite")
        if self.num_points is None:
            # Old saved configs include the input shape but have no explicit num_points.
            cloud = (self.input_features or {}).get(self.cloud_key)
            self.num_points = cloud.shape[0] if cloud and cloud.shape else POINTS
        check_point_count(self.num_points)
        self.d_sa_centers = tuple(self.d_sa_centers)
        if (
            len(self.d_sa_centers) != 2
            or any(type(n) is not int for n in self.d_sa_centers)
            or not 0 < self.d_sa_centers[1] <= self.d_sa_centers[0] <= self.num_points
        ):
            raise ValueError("d_sa_centers requires 0 < SA2 <= SA1 <= num_points")
        inputs, outputs = self.expected_features()
        self.input_features = self.input_features or inputs
        self.output_features = self.output_features or outputs
        self.validate_features()

    @property
    def cloud_key(self) -> str:
        return _ABLATIONS[self.ablation][0]

    @property
    def encoder_type(self) -> str:
        return _ABLATIONS[self.ablation][1]

    @property
    def representation(self) -> str:
        return "xyz" if self.cloud_key == CLOUD else "ee_vector_distance"

    @property
    def pointcloud_contract(self) -> dict[str, str | int]:
        """Derived run metadata. SSG v1 lacked the 259-to-256 global MLP."""
        return {
            "key": self.cloud_key,
            "representation": self.representation,
            "encoder": self.encoder_type,
            "encoder_version": 2 if self.encoder_type == "pointnetpp" else 1,
            "frame": "P02_base",
            "units": "m",
        }

    @property
    def action_dim(self) -> int:
        return len(ACTION_NAMES[self.action_key])

    def expected_features(self) -> tuple[dict[str, PolicyFeature], dict[str, PolicyFeature]]:
        return (
            {
                STATE: PolicyFeature(FeatureType.STATE, (len(STATE_NAMES),)),
                self.cloud_key: PolicyFeature(
                    FeatureType.ENV, (self.num_points, 3 if self.cloud_key == CLOUD else 4)
                ),
            },
            {"action": PolicyFeature(FeatureType.ACTION, (self.action_dim,))},
        )

    def validate_features(self) -> None:
        if (self.input_features, self.output_features) != self.expected_features():
            raise ValueError("FlowDP3 requires S4 [23], the selected point cloud and a single action view")
        if self.normalization_mapping.get("ENV") != NormalizationMode.IDENTITY:
            raise ValueError("geometry must stay in metres")

    @property
    def chunk_size(self) -> int:
        return self.horizon

    @property
    def observation_delta_indices(self) -> list[int]:
        return list(range(1 - self.n_obs_steps, 1))

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.horizon))

    @property
    def reward_delta_indices(self) -> None:
        return None

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(lr=1e-4, betas=(0.95, 0.999), weight_decay=1e-6)

    def get_scheduler_preset(self) -> None:
        return None
