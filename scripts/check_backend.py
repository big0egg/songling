"""Exercise PiPER FlowDP3 on synthetic observations, without data or hardware access."""

import argparse
import io

import torch
from lerobot.common.piper import ACTION_EE, ACTION_JOINT, CLOUD, STATE
from lerobot.optim import EMA
from lerobot.optim.ema import WarmupEMAConfig
from lerobot.policies import FlowDP3Config, get_policy_class


def check_policy(config: FlowDP3Config, batch_size: int) -> None:
    device = torch.device(config.device)
    torch.manual_seed(7)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    state = torch.randn(batch_size, config.n_obs_steps, 23, device=device)
    state[..., 12:15] *= 0.05
    xyz = (
        torch.randn(batch_size, config.n_obs_steps, config.num_points, 3, device=device)
        * 0.05
    )
    delta = xyz - state[..., None, 12:15]
    cloud = (
        xyz
        if config.cloud_key == CLOUD
        else torch.cat((delta, delta.norm(dim=-1, keepdim=True)), -1)
    )
    batch = {
        STATE: state,
        config.cloud_key: cloud,
        "action": torch.randn(batch_size, 16, config.action_dim, device=device),
        "action_is_pad": torch.zeros(batch_size, 16, device=device, dtype=torch.bool),
    }
    policy = get_policy_class(config.type)(config).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-4, foreach=False)
    ema = EMA(policy, WarmupEMAConfig(update_after_step=1))
    loss, _ = policy(batch)
    if not torch.isfinite(loss):
        raise RuntimeError("nonfinite loss")
    loss.backward()
    if any(p.grad is None for p in policy.parameters() if p.requires_grad):
        raise RuntimeError("missing policy gradients")
    torch.nn.utils.clip_grad_norm_(
        policy.parameters(), float("inf"), error_if_nonfinite=True
    )
    probe = next(policy.cloud_encoder.parameters())
    old = probe.detach().clone()
    opt.step()
    ema.step(policy)
    if torch.equal(old, probe):
        raise RuntimeError("point encoder did not update")
    opt.zero_grad(set_to_none=True)
    noise = torch.randn_like(batch["action"])
    policy.eval()
    with ema.average_parameters(policy):
        expected = policy.predict_action_chunk(batch, noise=noise)
    if expected.shape != (batch_size, config.horizon, config.action_dim):
        raise RuntimeError("invalid action chunk")
    buffer = io.BytesIO()
    torch.save(ema.state_dict(), buffer)
    del opt, ema, policy, probe
    buffer.seek(0)
    restored = get_policy_class(config.type)(config).to(device).eval()
    saved = torch.load(buffer, map_location="cpu", weights_only=True)
    restored.load_state_dict(saved["averages"], strict=True)
    torch.testing.assert_close(
        restored.predict_action_chunk(batch, noise=noise), expected
    )
    peak = (
        torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
    )
    print(
        f"PASS  {config.ablation} {config.action_key} | loss={loss.item():.6g} "
        f"| {config.cloud_key} | peak={peak:.0f} MiB | AdamW, EMA, action round trip",
        flush=True,
    )


def check_backend(
    backend: str,
    groups="ABCD",
    action_keys=(ACTION_JOINT, ACTION_EE),
    batch_size: int = 1,
    full_size: bool = False,
    n_obs_steps: int = 2,
) -> None:
    if backend == "cpu":
        device = "cpu"
        torch.set_num_threads(min(4, torch.get_num_threads()))
    else:
        stack = (
            "rocm" if torch.version.hip else ("cuda" if torch.version.cuda else "cpu")
        )
        if stack != backend or not torch.cuda.is_available():
            raise RuntimeError(
                f"Requested {backend}, got PyTorch build {stack}, GPU available={torch.cuda.is_available()}"
            )
        device = "cuda:0"
        print(torch.cuda.get_device_name(device))
    print(
        f"torch={torch.__version__} cuda={torch.version.cuda} hip={torch.version.hip} device={device}"
    )
    for group in groups:
        for key in action_keys:
            config = FlowDP3Config(
                device=device,
                ablation=group,
                action_key=key,
                n_obs_steps=n_obs_steps,
                d_sa_centers=(256, 128),
                radius1=0.04,
                radius2=0.14,
                down_dims=(512, 1024, 2048) if full_size else (16, 32, 64),
            )
            check_policy(config, batch_size)
    print(
        f"PASS  {backend} | groups={','.join(groups)} | batch={batch_size} | full_size={full_size} | obs={n_obs_steps}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "cuda", "rocm"), default="cpu")
    parser.add_argument(
        "--groups", choices=list("ABCD"), nargs="+", default=list("ABCD")
    )
    parser.add_argument("--action-key", choices=(ACTION_JOINT, ACTION_EE))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--n-obs-steps", type=int, choices=(1, 2), default=2)
    parser.add_argument("--full-size", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("expected a positive batch size")
    check_backend(
        args.backend,
        args.groups,
        [args.action_key] if args.action_key else (ACTION_JOINT, ACTION_EE),
        args.batch_size,
        args.full_size,
        args.n_obs_steps,
    )
