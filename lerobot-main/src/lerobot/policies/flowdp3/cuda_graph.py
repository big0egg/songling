"""Fixed-shape FP32 inference graph for one FlowDP3 D observation window."""

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from .consistency import integrate_actions

if TYPE_CHECKING:
    from .modeling_flowdp3 import FlowDP3Policy


class FlowDP3Graph:
    @torch.inference_mode()
    def __init__(self, policy: "FlowDP3Policy"):
        cfg = policy.config
        device = next(policy.parameters()).device
        if policy.training or device.type != "cuda" or cfg.ablation != "D" or cfg.use_amp:
            raise ValueError("FlowDP3 graph requires a CUDA FP32 D policy in eval mode")
        if any(p.dtype != torch.float32 for p in policy.parameters()):
            raise ValueError("expected FP32 parameters")
        self.inputs = {
            key: torch.zeros((1, cfg.n_obs_steps, *feature.shape), device=device, dtype=torch.float32)
            for key, feature in cfg.input_features.items()
        }
        self.noise = torch.zeros((1, cfg.horizon, cfg.action_dim), device=device, dtype=torch.float32)
        self.graph = torch.cuda.CUDAGraph()

        def run() -> Tensor:
            cond = policy._encode_observation(self.inputs)
            return integrate_actions(policy.model, cfg, cond, self.noise)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        # Data-dependent checks must run on every real batch, outside capture.
        debug = policy.cloud_encoder.debug_checks
        try:
            policy.cloud_encoder.debug_checks = False
            with torch.cuda.stream(stream):
                for _ in range(3):
                    run()
                stream.synchronize()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.result = run()
        finally:
            policy.cloud_encoder.debug_checks = debug

    @torch.inference_mode()
    def replay(self, policy: "FlowDP3Policy", batch: dict[str, Tensor], noise: Tensor | None) -> Tensor:
        if policy.training:
            raise ValueError("captured policy requires eval mode")
        policy.validate_batch(batch, require_action=False)
        for key, dest in self.inputs.items():
            src = batch[key]
            if src.shape != dest.shape or src.dtype != dest.dtype or src.device != dest.device:
                raise ValueError(f"expected one FP32 CUDA observation window for {key}")
        policy.cloud_encoder.validate_vectors(batch[policy.config.cloud_key])
        if noise is None:
            # Draw once per query, independently of graph capture and warmup.
            noise = torch.randn_like(self.noise)
        if (
            noise.shape != self.noise.shape
            or noise.dtype != self.noise.dtype
            or noise.device != self.noise.device
        ):
            raise ValueError(f"expected FP32 CUDA noise of shape {tuple(self.noise.shape)}")
        self.noise.copy_(noise)
        for key, dest in self.inputs.items():
            dest.copy_(batch[key])
        self.graph.replay()
        if not torch.isfinite(self.result).all():
            raise FloatingPointError("nonfinite action prediction")
        # The next replay will overwrite the static output buffer.
        return self.result.clone()
