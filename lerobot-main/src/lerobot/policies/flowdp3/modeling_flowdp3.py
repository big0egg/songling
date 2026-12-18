"""FlowDP3 for PiPER. Inputs and outputs use the LeRobot processor's normalized space."""

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from lerobot.common.piper import CLOUD, STATE
from lerobot.policies.pretrained import PreTrainedPolicy

from .conditional_unet1d import ConditionalUnet1D
from .configuration_flowdp3 import FlowDP3Config
from .consistency import consistency_loss, sample_actions
from .vision.ee_relation_pointnetpp_encoder import EERelationPointNetPPEncoder
from .vision.pointnetpp_encoder import PointNetPPEncoder

if TYPE_CHECKING:
    from .cuda_graph import FlowDP3Graph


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
        self.model = ConditionalUnet1D(config.action_dim, config.down_dims)
        self.inference_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        self.inference_graph: FlowDP3Graph | None = None
        self.reset()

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
        return self._encode_observation(batch)

    def _encode_observation(self, batch: dict[str, Tensor]) -> Tensor:
        points = self.cloud_encoder(batch[self.config.cloud_key].flatten(0, 1))
        state = self.state_encoder(batch[STATE].flatten(0, 1))
        return torch.cat((points, state), dim=-1).reshape(batch[STATE].shape[0], -1)

    def reset(self) -> None:
        self._previous: dict[str, Tensor] = {}
        self.last_action_chunk: Tensor | None = None

    def get_optim_params(self):
        return self.parameters()

    def enable_inference_graph(self) -> None:
        from .cuda_graph import FlowDP3Graph

        self.inference_graph = FlowDP3Graph(self)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        self.validate_batch(batch)
        return consistency_loss(
            self.model, self.config, self.encode_observation(batch), batch["action"], batch["action_is_pad"]
        )

    @torch.no_grad()
    def predict_action_chunk(
        self, batch: dict[str, Tensor], *, noise: Tensor | None = None, **kwargs
    ) -> Tensor:
        if self.inference_graph is not None:
            actions = self.inference_graph.replay(self, batch, noise)
        else:
            actions = sample_actions(self.model, self.config, self.encode_observation(batch), noise)
        start = self.config.n_obs_steps - 1
        return actions[:, start : start + self.config.n_action_steps]

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        """Replan every step. Duplicate the first frame only at the start of a rollout."""
        if batch[STATE].ndim == 2:
            current = {key: batch[key] for key in self.config.input_features}
            batch = {k: torch.stack((self._previous.get(k, v), v), dim=1) for k, v in current.items()}
        # Expose the exact normalized draw for shadow telemetry without sampling twice.
        if self.inference_events is not None:
            self.inference_events[0].record()
        self.last_action_chunk = self.predict_action_chunk(batch, **kwargs).detach()
        if self.inference_events is not None:
            self.inference_events[1].record()
        self._previous = {k: batch[k][:, -1].clone() for k in self.config.input_features}
        return self.last_action_chunk[:, 0]
