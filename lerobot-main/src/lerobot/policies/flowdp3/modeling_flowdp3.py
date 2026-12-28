"""FlowDP3 for PiPER. Inputs and outputs use the LeRobot processor's normalized space."""

from collections import deque
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from lerobot.common.piper import STATE
from lerobot.policies.checkpoint import SafetensorsCheckpoint
from lerobot.policies.chunk import ChunkPolicySpec, ExecutionMode
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.policies.rtc import RTCProcessor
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
                    *radii,
                    input_representation=config.representation,
                    num_centers=config.d_sa_centers if config.ablation == "D" else (128, 32),
                    debug_checks=True,
                )
        self.state_encoder = nn.Sequential(nn.Linear(23, 64), nn.ReLU(), nn.Linear(64, 64))
        self.model = ConditionalUnet1D(config.action_dim, config.down_dims, 128 * config.n_obs_steps)
        self.inference_events: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
        self.inference_graph: FlowDP3Graph | None = None
        self.init_rtc_processor()
        self.reset()

    def supports_rtc(self) -> bool:
        return True

    def chunk_inference_spec(self) -> ChunkPolicySpec:
        if self.config.n_obs_steps == 1:
            return super().chunk_inference_spec()
        # Only a runner collecting observations on every control slot can supply this window.
        return ChunkPolicySpec(
            prediction_steps=self.config.horizon,
            execution_steps=self.config.n_action_steps,
            modes=(ExecutionMode.CHUNK, ExecutionMode.RTC_GUIDED),
            current_observation_only=False,
        )

    def init_rtc_processor(self) -> None:
        rtc = self.config.rtc_config
        self.rtc_processor = None
        if rtc is not None and rtc.enabled:
            if rtc.mode != "guided" or not 0 < rtc.execution_horizon <= self.config.horizon:
                raise ValueError("FlowDP3 requires guided RTC with a prefix of 1 to 16 steps")
            if self.inference_graph is not None:
                raise ValueError("Guided RTC requires eager inference")
            self.rtc_processor = RTCProcessor(rtc)

    @classmethod
    def _load_checkpoint(
        cls, model: "FlowDP3Policy", checkpoint: SafetensorsCheckpoint, map_location: str, strict: bool
    ) -> "FlowDP3Policy":
        # LeRobot defaults to non-strict loading. Never evaluate a randomly initialized readout.
        shapes = checkpoint.shapes()
        for key, param in model.named_parameters():
            if key.endswith(".cond_encoder.1.weight") and shapes.get(key) != tuple(param.shape):
                raise ValueError(
                    f"Incompatible FlowDP3 FiLM weights for {key}. "
                    f"Use a matching U-Net trained with n_obs_steps={model.config.n_obs_steps}."
                )
        if isinstance(model.cloud_encoder, PointNetPPEncoder):
            required = {f"cloud_encoder.global_mlp.{k}" for k in model.cloud_encoder.global_mlp.state_dict()}
            if not required <= shapes.keys():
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
        """Concatenate 64 cloud and 64 state features per frame, oldest first."""
        self.validate_batch(batch, require_action=False)
        return self._encode_observation(batch)

    def _encode_observation(self, batch: dict[str, Tensor]) -> Tensor:
        points = self.cloud_encoder(batch[self.config.cloud_key].flatten(0, 1))
        state = self.state_encoder(batch[STATE].flatten(0, 1))
        return torch.cat((points, state), dim=-1).reshape(batch[STATE].shape[0], -1)

    def _single_frame(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        """LeRobot live inputs omit the singleton time axis present in training windows."""
        if batch[STATE].ndim == 2:
            if self.config.n_obs_steps != 1:
                raise ValueError("Dual-frame FlowDP3 requires two consecutive observations [t-1, t]")
            return {key: batch[key].unsqueeze(1) for key in self.config.input_features}
        return batch

    def reset(self) -> None:
        self._queues = {ACTION: deque(maxlen=self.config.n_action_steps)}
        self.last_action_chunk: Tensor | None = None
        self.action_index = -1

    def get_optim_params(self):
        return self.parameters()

    def enable_inference_graph(self) -> None:
        from .cuda_graph import FlowDP3Graph

        if self.rtc_processor is not None:
            raise ValueError("Guided RTC requires eager inference")
        self.inference_graph = FlowDP3Graph(self)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict | None]:
        self.validate_batch(batch)
        return consistency_loss(
            self.model, self.config, self._encode_observation(batch), batch["action"], batch["action_is_pad"]
        )

    @torch.no_grad()
    def predict_action_chunk(
        self,
        batch: dict[str, Tensor],
        *,
        noise: Tensor | None = None,
        inference_delay: int = 0,
        prev_chunk_left_over: Tensor | None = None,
        **kwargs,
    ) -> Tensor:
        """Predict the full model-space horizon. Only Sync slices it for playback."""
        batch = self._single_frame(batch)
        if self.rtc_processor is None and (prev_chunk_left_over is not None or inference_delay):
            raise ValueError("Action continuation requires enabled guided RTC")
        if self.inference_graph is not None:
            return self.inference_graph.replay(self, batch, noise)
        if self.rtc_processor is not None and self.inference_events is not None:
            self.inference_events[0].record()
        actions = sample_actions(
            self.model,
            self.config,
            self.encode_observation(batch),
            noise,
            rtc_processor=self.rtc_processor,
            inference_delay=inference_delay,
            prefix=prev_chunk_left_over,
        )
        if self.rtc_processor is not None and self.inference_events is not None:
            self.inference_events[1].record()
        return actions

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs) -> Tensor:
        """Sync uses the first eight targets and replans from a fresh frame when empty."""
        if self.rtc_processor is not None:
            raise RuntimeError("Use predict_action_chunk with the RTC engine")
        batch = self._single_frame(batch)
        queue = self._queues[ACTION]
        if not queue:
            if self.inference_events is not None:
                self.inference_events[0].record()
            self.last_action_chunk = self.predict_action_chunk(batch, **kwargs)[
                :, : self.config.n_action_steps
            ].detach()
            if self.inference_events is not None:
                self.inference_events[1].record()
            queue.extend(self.last_action_chunk.transpose(0, 1))
        else:
            self.validate_batch(batch, require_action=False)
            if batch[STATE].shape[0] != queue[0].shape[0]:
                raise ValueError("reset the action queue before changing batch size")
        self.action_index = self.config.n_action_steps - len(queue)
        return queue.popleft()
