"""Segmented FlowDP3 objective (MIT, see vision/LICENSE), global action-only path."""

import torch
from torch import Tensor, nn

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
def sample_actions(model: nn.Module, cfg: FlowDP3Config, cond: Tensor, noise: Tensor | None = None) -> Tensor:
    """At reference sigma_var=0 the consistency solver is exactly the Euler update."""
    shape = (len(cond), cfg.horizon, cfg.action_dim)
    if noise is None:
        noise = torch.randn(shape, device=cond.device, dtype=cond.dtype)
    if noise.shape != shape:
        raise ValueError(f"noise must have shape {shape}")
    x = integrate_actions(model, cfg, cond, noise)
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
