"""FlowDP3 for PiPER. Inputs and outputs use the LeRobot processor's normalized space."""

from collections import deque
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from lerobot.common.piper import STATE
from lerobot.policies.checkpoint import SafetensorsCheckpoint
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION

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

    def __init__(self, config: FlowDP3Config, *, encoder_seed: int | None = None, **kwargs):
        super().__init__(config, **kwargs)
        config.validate_features()
        radii = (config.radius1, config.radius2)
        # Train on CPU-initialized weights. Different encoder sizes must not shift
        # the state MLP, U-Net or training noise stream in paired experiments.
        with torch.random.fork_rng(devices=[], enabled=encoder_seed is not None):
            if encoder_seed is not None:
                torch.default_generator.manual_seed(encoder_seed)
            if config.encoder_type == "pointnetpp":
                self.cloud_encoder = PointNetPPEncoder(
                    *radii, input_dim=config.input_features[config.cloud_key].shape[-1]
                )
            else:
                self.cloud_encoder = EERelationPointNetPPEncoder(
                    *radii, input_representation=config.representation, debug_checks=True
                )
        self.state_encoder = nn.Sequential(nn.Linear(23, 64), nn.ReLU(), nn.Linear(64, 64))
        self.model = ConditionalUnet1D(config.action_dim, config.down_dims)
        self.inference_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        self.inference_graph: FlowDP3Graph | None = None
        self.reset()

    @classmethod
    def _load_checkpoint(
        cls, model: "FlowDP3Policy", checkpoint: SafetensorsCheckpoint, map_location: str, strict: bool
    ) -> "FlowDP3Policy":
        # LeRobot defaults to non-strict loading. Never evaluate a randomly initialized readout.
        if isinstance(model.cloud_encoder, PointNetPPEncoder):
            required = {f"cloud_encoder.global_mlp.{k}" for k in model.cloud_encoder.global_mlp.state_dict()}
            if not required <= checkpoint.keys():
                raise ValueError("Incompatible A/B checkpoint: missing global_mlp weights. Retrain SSG v2.")
        return super()._load_checkpoint(model, checkpoint, map_location, strict)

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
        self._queues = {ACTION: deque(maxlen=self.config.n_action_steps)}
        self.last_action_chunk: Tensor | None = None
        self.action_index = -1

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
        """Like LeRobot DiffusionPolicy, update observations every tick and refill only when empty."""
        if batch[STATE].ndim == 2:
            current = {key: batch[key] for key in self.config.input_features}
            batch = {k: torch.stack((self._previous.get(k, v), v), dim=1) for k, v in current.items()}
        queue = self._queues[ACTION]
        if not queue:
            if self.inference_events is not None:
                self.inference_events[0].record()
            self.last_action_chunk = self.predict_action_chunk(batch, **kwargs).detach()
            if self.inference_events is not None:
                self.inference_events[1].record()
            queue.extend(self.last_action_chunk.transpose(0, 1))
        else:
            self.validate_batch(batch, require_action=False)
            if batch[STATE].shape[0] != queue[0].shape[0]:
                raise ValueError("reset the action queue before changing batch size")
        self._previous = {k: batch[k][:, -1].clone() for k in self.config.input_features}
        self.action_index = self.config.n_action_steps - len(queue)
        return queue.popleft()
