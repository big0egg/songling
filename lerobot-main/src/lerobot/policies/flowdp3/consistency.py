"""Segmented FlowDP3 objective (MIT, see vision/LICENSE), global action-only path."""

import torch
from torch import Tensor, nn

from lerobot.policies.common.flow_matching import FlowConvention, euler_integrate
from lerobot.policies.rtc import RTCProcessor

from .configuration_flowdp3 import FlowDP3Config


def consistency_loss(
    model: nn.Module,
    cfg: FlowDP3Config,
    cond: Tensor,
    action: Tensor,
    pad: Tensor,
    *,
    noise: Tensor | None = None,
    time: Tensor | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Sample one straight path per action chunk. Keep gradients through both predictions."""
    if pad.all(dim=1).any():
        raise ValueError("action window has no valid targets")
    noise = torch.randn_like(action) if noise is None else noise
    if time is None:
        time = torch.rand(len(action), device=action.device) * (1 - cfg.fm_eps) + cfg.fm_eps
    t = time[:, None, None]
    r = (t + cfg.delta).clamp(max=1)
    end = (t * cfg.num_segments).ceil().clamp(min=1) / cfg.num_segments
    mask = pad.unsqueeze(-1)

    def interpolate(u: Tensor) -> Tensor:
        return (u * action + (1 - u) * noise).masked_fill(mask, 0)

    xt, xr = interpolate(t), interpolate(r)
    vt = model(xt, t.flatten() * cfg.fm_time_scale, cond)
    vr = model(xr, r.flatten() * cfg.fm_time_scale, cond)
    ft = xt + (end - t) * vt
    fr = torch.where(r < 1, xr + (end - r) * vr, interpolate(end))

    def mean_valid(error: Tensor) -> Tensor:
        count = (~pad).sum(dim=1) * action.shape[-1]
        return (error.masked_fill(mask, 0).sum(dim=(1, 2)) / count).mean()

    position = mean_valid((ft - fr).square())
    velocity = mean_valid((vt - vr).square() * ((end - t) > 1.01 * cfg.delta))
    weighted = cfg.alpha * velocity
    loss = position + weighted
    return loss, {
        "consistency_loss": position.item(),
        "velocity_loss": velocity.item(),
        "weighted_velocity_loss": weighted.item(),
    }


@torch.no_grad()
def sample_actions(
    model: nn.Module,
    cfg: FlowDP3Config,
    cond: Tensor,
    noise: Tensor | None = None,
    *,
    rtc_processor: RTCProcessor | None = None,
    inference_delay: int = 0,
    prefix: Tensor | None = None,
) -> Tensor:
    """At reference sigma_var=0 the consistency solver is exactly the Euler update."""
    shape = (len(cond), cfg.horizon, cfg.action_dim)
    if noise is None:
        noise = torch.randn(shape, device=cond.device, dtype=cond.dtype)
    if noise.shape != shape:
        raise ValueError(f"noise must have shape {shape}")
    if rtc_processor is None:
        x = integrate_actions(model, cfg, cond, noise)
    else:
        if inference_delay < 0 or (prefix is None and inference_delay):
            raise ValueError("RTC delay must be nonnegative and requires a continuation")
        if prefix is not None and (
            prefix.ndim not in (2, 3)
            or prefix.shape[-1] != cfg.action_dim
            or not 0 < prefix.shape[-2] <= cfg.horizon
            or (prefix.shape[0] if prefix.ndim == 3 else 1) != len(cond)
            or not torch.isfinite(prefix).all()
        ):
            raise ValueError("Invalid FlowDP3 RTC continuation")

        def velocity(x_t: Tensor, time: Tensor) -> Tensor:
            # RTC enables gradients in its callback. Include the velocity Jacobian
            # in the correction by tracking the input before evaluating the U-Net.
            if torch.is_grad_enabled():
                x_t.requires_grad_(True)
            return model(x_t, time * cfg.fm_time_scale, cond)

        # Host schedule avoids synchronizing the accelerator for each RTC timestamp.
        x = euler_integrate(
            velocity,
            noise,
            convention=FlowConvention.NOISE_AT_ZERO,
            time_grid=torch.linspace(cfg.fm_eps, 1, cfg.num_inference_steps + 1, device="cpu"),
            rtc_processor=rtc_processor,
            rtc_enabled=True,
            inference_delay=inference_delay,
            prev_chunk_left_over=prefix,
            execution_horizon=rtc_processor.rtc_config.execution_horizon,
        )
    if not torch.isfinite(x).all():
        raise FloatingPointError("nonfinite action prediction")
    return x


def integrate_actions(model: nn.Module, cfg: FlowDP3Config, cond: Tensor, noise: Tensor) -> Tensor:
    """Tensor-only Euler steps shared by eager inference and CUDA graph capture."""
    x = noise
    dt = (1 - cfg.fm_eps) / cfg.num_inference_steps
    for i in range(cfg.num_inference_steps):
        time = x.new_full((len(cond),), (cfg.fm_eps + i * dt) * cfg.fm_time_scale)
        x = x + dt * model(x, time, cond)
    return x
