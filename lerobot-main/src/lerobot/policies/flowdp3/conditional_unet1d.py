"""FlowDP3 FiLM branch adapted from 3D-Diffusion-Policy (MIT, see vision/LICENSE)."""

import math

import torch
from torch import Tensor, nn


class SinusoidalPosEmb(nn.Module):
    def forward(self, t: Tensor) -> Tensor:
        frequency = torch.exp(torch.arange(64, device=t.device) * (-math.log(10000) / 63))
        phase = t[:, None] * frequency
        return torch.cat((phase.sin(), phase.cos()), dim=-1)


class Conv1dBlock(nn.Module):
    def __init__(self, inp: int, out: int):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(inp, out, 5, padding=2), nn.GroupNorm(8, out), nn.Mish())

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, inp: int, out: int, cond_dim: int):
        super().__init__()
        self.blocks = nn.ModuleList([Conv1dBlock(inp, out), Conv1dBlock(out, out)])
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, out * 2))
        self.residual_conv = nn.Conv1d(inp, out, 1) if inp != out else nn.Identity()

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        scale, bias = self.cond_encoder(cond).unsqueeze(-1).chunk(2, dim=1)
        return self.blocks[1](scale * self.blocks[0](x) + bias) + self.residual_conv(x)


class Resample(nn.Module):
    def __init__(self, dim: int, *, up: bool):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim, dim, 4, 2, 1) if up else nn.Conv1d(dim, dim, 3, 2, 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


class ConditionalUnet1D(nn.Module):
    """16-step velocity field conditioned on time and ordered observation embeddings."""

    def __init__(self, action_dim: int, down_dims: tuple[int, ...], observation_dim: int = 128):
        super().__init__()
        cond_dim = 128 + observation_dim
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(), nn.Linear(128, 512), nn.Mish(), nn.Linear(512, 128)
        )
        pairs = list(zip((action_dim, *down_dims[:-1]), down_dims, strict=True))
        self.down_modules = nn.ModuleList(
            nn.ModuleList(
                [
                    ResidualBlock(i, o, cond_dim),
                    ResidualBlock(o, o, cond_dim),
                    Resample(o, up=False) if level < len(pairs) - 1 else nn.Identity(),
                ]
            )
            for level, (i, o) in enumerate(pairs)
        )
        self.mid_modules = nn.ModuleList(
            ResidualBlock(down_dims[-1], down_dims[-1], cond_dim) for _ in range(2)
        )
        self.up_modules = nn.ModuleList(
            nn.ModuleList(
                [ResidualBlock(2 * o, i, cond_dim), ResidualBlock(i, i, cond_dim), Resample(i, up=True)]
            )
            for i, o in reversed(pairs[1:])
        )
        self.final_conv = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0]), nn.Conv1d(down_dims[0], action_dim, 1)
        )

    def forward(self, sample: Tensor, timestep: Tensor, global_cond: Tensor) -> Tensor:
        x = sample.transpose(1, 2)
        cond = torch.cat((self.diffusion_step_encoder(timestep), global_cond), dim=-1)
        skips = []
        for first, second, down in self.down_modules:
            x = second(first(x, cond), cond)
            skips.append(x)
            x = down(x)
        for block in self.mid_modules:
            x = block(x, cond)
        for first, second, up in self.up_modules:
            x = torch.cat((x, skips.pop()), dim=1)
            x = up(second(first(x, cond), cond))
        return self.final_conv(x).transpose(1, 2)
