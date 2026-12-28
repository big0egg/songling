"""Train FlowDP3 on observed, exported PiPER demonstrations. No robot or camera access."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import yaml
from eval_flowdp3 import evaluate, validate_pointcloud, validate_stats
from lerobot.common.piper import ACTION_EE, ACTION_JOINT
from lerobot.datasets.piper import DATASETS_ROOT, PiperTrainingView, load_task
from lerobot.datasets.piper.sampling import sampling_for_run
from lerobot.optim import EMA
from lerobot.optim.ema import WarmupEMAConfig
from lerobot.policies import FlowDP3Config, get_policy_class, make_pre_post_processors
from lerobot.processor.piper_geometry.calibration import Workspace
from torch.utils.data import default_collate
from wandb_logger import RunLogger, action_label


def parse_stride(value: str) -> int | str:
    if value == "auto":
        return value
    if not value.isdecimal() or int(value) < 1:
        raise argparse.ArgumentTypeError("expected auto or a positive integer")
    return int(value)


def arguments(*, sweep=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/train/pick_place.yaml"))
    p.add_argument("--task-id", type=int, default=0)
    p.add_argument("--datasets-root", type=Path, default=DATASETS_ROOT)
    p.add_argument(
        "--target-action-fps",
        type=int,
        help="Action rate in Hz (overrides sampling.target_action_fps)",
    )
    p.add_argument(
        "--sampling-stride",
        type=parse_stride,
        help="auto or a positive frame step matching the target rate",
    )
    p.add_argument("--val-recordings", nargs="+", default=["episode_000002"])
    if sweep:
        p.add_argument(
            "--groups", nargs="+", choices=list("ABCD"), default=list("ABCD")
        )
    else:
        p.add_argument("--ablation", choices=list("ABCD"), default="D")
    p.add_argument(
        "--action-key", choices=[ACTION_JOINT, ACTION_EE], default=ACTION_JOINT
    )
    p.add_argument(
        "--joint-mode",
        choices=["absolute", "relative"],
        default="absolute",
        help="J7 targets relative to the observed joints at chunk start or absolute (default: %(default)s)",
    )
    p.add_argument("--full-size", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--steps",
        type=int,
        default=50_000,
        help="Updates per model (default: %(default)s)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=80,
        help="Windows per batch (default: %(default)s)",
    )
    p.add_argument(
        "--val-every",
        type=int,
        default=5_000,
        help="Validate EMA every N updates (default: %(default)s)",
    )
    p.add_argument(
        "--save-every",
        type=int,
        default=5_000,
        help="Replace latest.pt every N updates (default: %(default)s)",
    )
    p.add_argument(
        "--val-windows", type=int, default=0, help="0 evaluates every held-out window"
    )
    p.add_argument(
        "--warmup", type=int, default=0, help="Positive enables warmup and cosine decay"
    )
    p.add_argument(
        "--wandb-mode", choices=["online", "offline", "disabled"], default="offline"
    )
    p.add_argument(
        "--output", type=Path, default=Path("outputs/ablation") if sweep else None
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Continue OUTPUT/latest.pt using the same settings",
    )
    p.add_argument(
        "--stop-after",
        type=int,
        help="Stop early without changing the planned schedule",
    )
    a = p.parse_args()
    if a.joint_mode == "relative" and a.action_key != ACTION_JOINT:
        p.error("--joint-mode relative requires --action-key action_joint")
    if (
        min(a.steps, a.batch_size, a.val_every, a.save_every) < 1
        or a.val_windows < 0
        or not 0 <= a.warmup < a.steps
    ):
        p.error("invalid batch size, training budget or interval")
    if a.stop_after is not None and not 1 <= a.stop_after <= a.steps:
        p.error("--stop-after must be within the training budget")
    if a.resume and not a.output:
        p.error("resume requires --output")
    if sweep and len(set(a.groups)) != len(a.groups):
        p.error("--groups cannot contain duplicate groups")
    return a


def sampling_options(params: dict, args: argparse.Namespace) -> dict:
    """Keep data sampling out of the policy config, including during ablations."""
    options = params.pop("sampling", {})
    if not isinstance(options, dict) or options.keys() - {
        "target_action_fps",
        "sampling_stride",
    }:
        raise ValueError("sampling accepts only target_action_fps and sampling_stride")
    if args.target_action_fps is not None:
        options["target_action_fps"] = args.target_action_fps
    if args.sampling_stride is not None:
        options["sampling_stride"] = args.sampling_stride
    if "target_action_fps" in options and options["target_action_fps"] is None:
        raise ValueError("target_action_fps must be a positive integer")
    return options


def save_checkpoint(path, run, stats, policy, optimizer, ema, step, rng, logger, best):
    temp = path.with_suffix(".tmp")
    torch.save(
        {
            "run": run,
            "stats": stats,
            "model": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "ema": ema.state_dict(),
            "step": step,
            "best": best,
            "sampler_rng": rng.get_state(),
            "cpu_rng": torch.get_rng_state(),
            "gpu_rng": torch.cuda.get_rng_state() if run["device"] == "cuda" else None,
            "wandb_id": logger.run.id
            if logger.run and run["wandb_mode"] == "online"
            else None,
        },
        temp,
    )
    temp.replace(path)


def train(a, *, skip_completed=False):
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable. Use --device cpu for CPU tests.")
    torch.manual_seed(a.seed)
    task, _ = load_task(a.task_id)
    params = yaml.safe_load(a.config.read_text())
    sampling = sampling_options(params, a)
    if a.full_size:
        params["down_dims"] = [512, 1024, 2048]
    for key in ("action_key", "ablation", "joint_mode"):
        if key in params and params[key] != getattr(a, key):
            raise ValueError(
                f"{key} in {a.config} conflicts with the selected training view"
            )
        params[key] = getattr(a, key)
    cfg = FlowDP3Config(device=a.device, **params)
    params["n_obs_steps"] = cfg.n_obs_steps
    view = PiperTrainingView.from_task_id(
        a.task_id, cfg, datasets_root=a.datasets_root, **sampling
    )
    training, validation = view.split_windows(set(a.val_recordings))
    print(
        f"Sampling {view.sampling.dataset_fps} -> {view.sampling.target_action_fps} Hz, "
        f"stride={view.sampling.sampling_stride}, observations={list(view.sampling.observation_offsets)}, "
        f"offsets={list(view.sampling.offsets)}. "
        f"Train/validation windows={len(training)}/{len(validation)}, "
        f"short segments skipped={training.skipped_segments}/{validation.skipped_segments}",
        flush=True,
    )
    stats = training.fit_stats()
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    manifest = (view.dataset.root / "meta/piper.json").read_bytes()
    workspace = Workspace(json.loads(manifest)["calibration"])
    workspace.require_real()
    if workspace.geometry.num_points != cfg.num_points:
        raise ValueError("point count differs from the calibrated workspace")
    encoder_seed = (a.seed + 1) % 2**64
    policy = get_policy_class(cfg.type)(cfg, encoder_seed=encoder_seed).to(cfg.device)
    preset = cfg.get_optimizer_preset()
    optimizer = torch.optim.AdamW(
        policy.get_optim_params(),
        lr=preset.lr,
        betas=preset.betas,
        eps=preset.eps,
        weight_decay=preset.weight_decay,
        foreach=False,
    )
    # Reference EMAModel uses decay 0 on each of the first two updates.
    ema = EMA(policy, WarmupEMAConfig(update_after_step=1))
    rng = torch.Generator().manual_seed(a.seed)
    run = {
        "task_id": a.task_id,
        "task": task.name,
        "policy": params,
        "sampling": view.sampling.metadata(),
        "pointcloud": cfg.pointcloud_contract,
        "encoder_seed": encoder_seed,
        "encoder_parameters": sum(p.numel() for p in policy.cloud_encoder.parameters()),
        "datasets_root": str(a.datasets_root),
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "calibration_id": workspace.profile["calibration_id"],
        "validation": sorted(a.val_recordings),
        "train_count": len(training),
        "val_count": len(validation),
        "val_windows": a.val_windows,
        "val_every": a.val_every,
        "save_every": a.save_every,
        "steps": a.steps,
        "warmup": a.warmup,
        "seed": a.seed,
        "batch_size": a.batch_size,
        "device": a.device,
        "wandb_mode": a.wandb_mode,
        "lr": preset.lr,
        "parameters": sum(p.numel() for p in policy.parameters()),
    }
    label = action_label(a.action_key, a.joint_mode)
    root = (
        a.output
        or Path("outputs")
        / f"{task.name}-{a.ablation}-{label}-seed{a.seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    )
    checkpoint = root / "latest.pt"
    best_dir = root / "best_ema"
    best_sampling = best_dir / "sampling.json"
    best_evaluation = best_dir / "evaluation.json"
    run_path = root / "run.json"
    start, stop, best, run_id = 0, a.stop_after or a.steps, float("inf"), None
    if a.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        validate_pointcloud(saved["run"], cfg)
        disk_run = json.loads(run_path.read_text())
        for previous in (saved["run"], disk_run):
            previous_sampling = sampling_for_run(previous, cfg.horizon, task.directory)
            if previous_sampling != view.sampling:
                raise ValueError(
                    "checkpoint sampling settings differ from the requested action rate"
                )
            # The checkpoint interval may change on resume and is absent in older runs.
            normalized = previous | {
                "sampling": previous_sampling.metadata(),
                "save_every": a.save_every,
                "policy": {"joint_mode": "absolute", **previous["policy"]},
            }
            if normalized != run:
                raise ValueError(
                    "checkpoint dataset, model or training settings differ"
                )
        validate_stats(saved["stats"], stats)
        if skip_completed and saved["step"] == stop == saved["ema"]["num_updates"]:
            print(f"Already completed {root} at step {stop}", flush=True)
            return
        policy.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        ema.load_state_dict(saved["ema"])
        start, best, run_id = saved["step"], saved["best"], saved["wandb_id"]
        if start >= stop or ema.num_updates != start:
            raise ValueError("no remaining updates or inconsistent EMA step")
        # A validation between full checkpoints may have exported a better EMA.
        if best_evaluation.is_file():
            recorded = json.loads(best_evaluation.read_text())
            if start < recorded["step"] <= a.steps:
                best = min(best, recorded["val/action_mse"])
        rng.set_state(saved["sampler_rng"])
        torch.set_rng_state(saved["cpu_rng"])
        if a.device == "cuda":
            torch.cuda.set_rng_state(saved["gpu_rng"])
        if "sampling" not in disk_run and best_dir.is_dir():
            # A verified consecutive-frame checkpoint may keep its old best EMA.
            best_sampling.write_text(json.dumps(run["sampling"], indent=2))
        if disk_run != run:
            run_path.write_text(json.dumps(run, indent=2))
        del saved
    else:
        root.mkdir(parents=True, exist_ok=False)
        run_path.write_text(json.dumps(run, indent=2))
    print(root, run, flush=True)
    logger = RunLogger(root, a.wandb_mode, run, run_id)
    success = False
    try:
        for step in range(start + 1, stop + 1):
            policy.train()
            begin = time.perf_counter()
            indices = torch.randint(
                len(training), (a.batch_size,), generator=rng
            ).tolist()
            batch = pre(default_collate([training[i] for i in indices]))
            if a.warmup:
                scale = (
                    step / a.warmup
                    if step <= a.warmup
                    else (
                        1 + math.cos(math.pi * (step - a.warmup) / (a.steps - a.warmup))
                    )
                    / 2
                )
                optimizer.param_groups[0]["lr"] = preset.lr * scale
            optimizer.zero_grad(set_to_none=True)
            loss, parts = policy(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at update {step}")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                policy.parameters(), float("inf"), error_if_nonfinite=True
            )
            if step == start + 1:
                probe = next(policy.cloud_encoder.parameters())
                before = probe.detach().clone()
            optimizer.step()
            ema.step(policy)
            if (
                step == start + 1
                and optimizer.param_groups[0]["lr"] > 0
                and torch.equal(before, probe)
            ):
                raise RuntimeError("point encoder did not update")
            metrics = {f"train/{key}": val for key, val in parts.items()}
            metrics.update(
                {
                    "train/loss": loss.item(),
                    "train/grad_norm": grad.item(),
                    "train/lr": optimizer.param_groups[0]["lr"],
                    "train/ema_decay": ema.decay,
                }
            )
            if a.device == "cuda":
                torch.cuda.synchronize()
                metrics["system/peak_allocated_mib"] = (
                    torch.cuda.max_memory_allocated() / 2**20
                )
            elapsed = time.perf_counter() - begin
            metrics["system/step_seconds"] = elapsed
            metrics["system/windows_per_second"] = a.batch_size / elapsed
            plot = jerk_plot = None
            # A planned pause must not give one group extra chances to select a best EMA.
            if step % a.val_every == 0 or step == a.steps:
                plot = root / f"validation-{step:06d}.png"
                if a.action_key == ACTION_JOINT:
                    jerk_plot = root / f"joint-jerk-{step:06d}.png"
                with ema.average_parameters(policy):
                    metrics.update(
                        evaluate(
                            policy,
                            pre,
                            post,
                            validation,
                            workspace,
                            run,
                            plot,
                            jerk_plot,
                        )
                    )
                    if metrics["val/action_mse"] < best:
                        best = metrics["val/action_mse"]
                        policy.save_pretrained(best_dir)
                        pre.save_pretrained(best_dir)
                        post.save_pretrained(best_dir)
                        best_sampling.write_text(json.dumps(run["sampling"], indent=2))
                        best_evaluation.write_text(
                            json.dumps({"step": step, **metrics}, indent=2)
                        )
            if step % a.save_every == 0 or step == stop:
                save_checkpoint(
                    checkpoint,
                    run,
                    stats,
                    policy,
                    optimizer,
                    ema,
                    step,
                    rng,
                    logger,
                    best,
                )
            logger.log(step, metrics, plot, jerk_plot)
        success = True
    finally:
        logger.close(success)


if __name__ == "__main__":
    train(arguments())
