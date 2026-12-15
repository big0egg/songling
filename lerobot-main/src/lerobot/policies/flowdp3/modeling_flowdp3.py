"""Encoder-only milestone. Never fabricate a training loss or a robot command."""

import torch
from torch import Tensor, nn

from lerobot.common.piper import CLOUD, STATE
from lerobot.policies.pretrained import PreTrainedPolicy

from .configuration_flowdp3 import FlowDP3Config
from .vision.ee_relation_pointnetpp_encoder import EERelationPointNetPPEncoder
from .vision.pointnetpp_encoder import PointNetPPEncoder


class FlowDP3Policy(PreTrainedPolicy):
    config_class = FlowDP3Config
    name = "flowdp3"

    def __init__(self, config: FlowDP3Config, **kwargs):
        super().__init__(config, **kwargs)
        config.validate_features()
        radii = (config.radius1, config.radius2)
        if config.ablation in ("A", "B"):
            self.cloud_encoder = PointNetPPEncoder(
                *radii, input_dim=config.input_features[config.cloud_key].shape[-1]
            )
        else:
            representation = "xyz" if config.cloud_key == CLOUD else "ee_vector_distance"
            self.cloud_encoder = EERelationPointNetPPEncoder(
                *radii, input_representation=representation, debug_checks=True
            )
        self.state_encoder = nn.Sequential(nn.Linear(23, 64), nn.ReLU(), nn.Linear(64, 64))

    def validate_batch(self, batch: dict[str, Tensor], *, require_action: bool = True) -> None:
        cfg = self.config
        sizes = {key: (cfg.n_obs_steps, *feature.shape) for key, feature in cfg.input_features.items()}
        if require_action:
            sizes["action"] = (cfg.horizon, cfg.action_dim)
        size = None
        for key, shape in sizes.items():
            value = batch.get(key)
            if (
                not isinstance(value, Tensor)
                or tuple(value.shape[1:]) != shape
                or not value.shape[0]
                or not value.is_floating_point()
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"expected finite {key} of shape [B,{shape}]")
            if size is not None and size != value.shape[0]:
                raise ValueError("inconsistent batch sizes")
            size = value.shape[0]
        if require_action:
            pad = batch.get("action_is_pad")
            if not isinstance(pad, Tensor) or pad.dtype != torch.bool or pad.shape != (size, cfg.horizon):
                raise ValueError("missing or invalid action_is_pad")

    def encode_observation(self, batch: dict[str, Tensor]) -> Tensor:
        """Return concatenated point and state embeddings in chronological order."""
        self.validate_batch(batch, require_action=False)
        points = self.cloud_encoder(batch[self.config.cloud_key].flatten(0, 1))
        state = self.state_encoder(batch[STATE].flatten(0, 1))
        return torch.cat((points, state), dim=-1).reshape(batch[STATE].shape[0], -1)

    def reset(self) -> None:
        """The v0.1 encoder is stateless. The caller passes both observation frames."""

    def get_optim_params(self):
        raise NotImplementedError("FlowDP3 training is not available in v0.1")

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        raise NotImplementedError("Flow matching and its loss are not implemented in v0.1")

    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        raise NotImplementedError("No action sampler is available in v0.1")

    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        raise NotImplementedError("Action selection is disabled in v0.1")
