"""Verify PyTorch and the local FlowDP3 encoders without a camera, robot or dataset."""

import argparse
import io

import torch
from lerobot.common.piper import DISTANCE, STATE
from lerobot.policies import FlowDP3Config, get_policy_class
from torch import nn


def check_backend(backend: str) -> None:
    if backend == "cpu":
        device = torch.device("cpu")
        torch.set_num_threads(min(4, torch.get_num_threads()))
    else:
        stack = (
            "rocm" if torch.version.hip else ("cuda" if torch.version.cuda else "cpu")
        )
        if stack != backend or not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested {backend}, got PyTorch build {stack}, GPU available={torch.cuda.is_available()}"
            )
        device = torch.device("cuda:0")
        print(torch.cuda.get_device_name(device))
    print(
        f"torch={torch.__version__} cuda={torch.version.cuda} hip={torch.version.hip} device={device}"
    )
    torch.manual_seed(7)
    config = FlowDP3Config(device=str(device), down_dims=(16, 32, 64))
    encoder = get_policy_class(config.type)(config).to(device)
    conv = nn.Conv1d(16, 8, 3).to(device)
    opt = torch.optim.AdamW(
        [*encoder.parameters(), *conv.parameters()], lr=1e-4, foreach=False
    )
    xyz = torch.randn(1, 2, config.num_points, 3, device=device) * 0.05
    cloud = torch.cat((xyz, xyz.norm(dim=-1, keepdim=True)), dim=-1)
    batch = {STATE: torch.randn(1, 2, 23, device=device), DISTANCE: cloud}
    embeddings = encoder.encode_observation(batch)
    # Synthetic gradient probe for the backend only. No policy loss or actions.
    result = conv(embeddings.view(1, 16, 16))
    (result.square().mean()).backward()
    if not all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in (*encoder.cloud_encoder.parameters(), *encoder.state_encoder.parameters())
    ):
        raise RuntimeError("invalid encoder gradients")
    old = conv.weight.detach().clone()
    opt.step()
    if torch.equal(old, conv.weight) or not torch.isfinite(conv.weight).all():
        raise RuntimeError("optimizer did not produce a finite update")
    buffer = io.BytesIO()
    torch.save(encoder.state_dict(), buffer)
    buffer.seek(0)
    restored = get_policy_class(config.type)(config).to(device)
    restored.load_state_dict(torch.load(buffer, map_location=device, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(
            restored.encode_observation(batch), encoder.encode_observation(batch)
        )
    print(
        f"PASS  {backend} | encoder backward | Conv1d | AdamW | in-memory weight round trip"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda", "rocm"), default="cpu")
    check_backend(parser.parse_args().backend)
