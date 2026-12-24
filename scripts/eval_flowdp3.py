"""Evaluate an EMA checkpoint on held-out PiPER windows without accessing hardware."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.piper import PiperTrainingView, load_task
from lerobot.datasets.piper.sampling import sampling_for_run
from lerobot.policies import FlowDP3Config, get_policy_class, make_pre_post_processors
from lerobot.processor.piper_geometry.calibration import Workspace
from torch.utils.data import DataLoader, Subset


def validate_pointcloud(run: dict, cfg: FlowDP3Config) -> None:
    if run.get("policy", {}).get("n_obs_steps") != 1:
        raise ValueError(
            "Expected a single-frame FlowDP3 run with n_obs_steps=1. Retrain this checkpoint."
        )
    if run.get("pointcloud") != cfg.pointcloud_contract:
        raise ValueError(
            "checkpoint point cloud representation or encoder version differs"
        )


def validate_stats(saved: dict, expected: dict) -> None:
    """Verify the checkpoint's normalizer against the selected training rows only."""
    for key, fields in expected.items():
        for name, value in fields.items():
            actual = saved.get(key, {}).get(name)
            if (
                not isinstance(actual, torch.Tensor)
                or actual.shape != value.shape
                or actual.dtype != value.dtype
                or not torch.allclose(actual, value, rtol=1e-5, atol=1e-7)
            ):
                raise ValueError(
                    f"checkpoint normalization statistics differ for {key}.{name}"
                )


def tcp(
    actions: torch.Tensor, workspace: Workspace
) -> tuple[torch.Tensor, torch.Tensor]:
    if actions.shape[-1] == 7:
        poses = np.stack(
            [workspace.target_pose(q) for q in actions[..., :6].reshape(-1, 6).numpy()]
        )
        actions = torch.as_tensor(poses).reshape(*actions.shape[:-1], 9)
    a, b = actions[..., 3:6], actions[..., 6:9]
    x = torch.nn.functional.normalize(a, dim=-1)
    y = torch.nn.functional.normalize(b - (x * b).sum(-1, keepdim=True) * x, dim=-1)
    rotation = torch.stack((x, y, torch.linalg.cross(x, y)), dim=-1)
    return actions[..., :3], rotation


def physical_metrics(pred, truth, workspace):
    pos, rot = tcp(pred, workspace)
    target_pos, target_rot = tcp(truth, workspace)
    cos = ((rot * target_rot).sum((-1, -2)) - 1) / 2
    metrics = {
        "val/tcp_position_error_mm": (pos - target_pos).norm(dim=-1).mean().item()
        * 1000,
        "val/rotation_error_deg": torch.rad2deg(cos.clamp(-1, 1).acos()).mean().item(),
        "val/gripper_mae_mm": (pred[..., -1] - truth[..., -1]).abs().mean().item()
        * 1000,
    }
    if pred.shape[-1] == 7:
        metrics["val/joint_mae_deg"] = (
            torch.rad2deg((pred[..., :6] - truth[..., :6]).abs()).mean().item()
        )
    return metrics, pos, target_pos


def plot_actions(path, pred, truth, pos, target_pos, action_fps):
    from matplotlib.figure import Figure

    joint = pred.shape[-1] == 7
    rows = 3 if joint else 2
    fig = Figure(figsize=(12, 2.9 * rows), layout="constrained")
    for i in range(6 if joint else 3):
        ax = fig.add_subplot(rows, 3, i + 1)
        scale = 180 / np.pi if joint else 1000
        ax.plot(truth[:, 0, i] * scale, label="Target", color="black")
        ax.plot(pred[:, 0, i] * scale, label="EMA", color="#007c89")
        ax.set_title(f"Joint {i + 1} (deg)" if joint else f"TCP {'XYZ'[i]} (mm)")
        if i == 0:
            ax.legend()
    ax = fig.add_subplot(rows, 3, 3 * rows - 2)
    ax.plot(truth[:, 0, -1] * 1000, color="black")
    ax.plot(pred[:, 0, -1] * 1000, color="#007c89")
    ax.set_title("Gripper (mm)")
    ax = fig.add_subplot(rows, 3, 3 * rows - 1, projection="3d")
    ax.plot(*target_pos[:, 0].T.numpy(), color="black")
    ax.plot(*pos[:, 0].T.numpy(), color="#007c89")
    ax.set_title("TCP path (m)")
    ax = fig.add_subplot(rows, 3, 3 * rows)
    ax.plot(
        np.arange(pos.shape[1]) * 1000 / action_fps,
        (pos - target_pos).norm(dim=-1).mean(0) * 1000,
        color="#007c89",
    )
    ax.set_xlabel("Time from observation (ms)")
    ax.set_title("TCP error by horizon (mm)")
    fig.suptitle("Held-out windows in recording order  /  first predicted action")
    fig.savefig(path, dpi=115)


def plot_joint_jerk(
    path: Path, pred: torch.Tensor, truth: torch.Tensor, fps: int
) -> dict[str, float]:
    """Compare physical J7 targets within each window, before RTC or execution."""
    from matplotlib.figure import Figure

    # [source, window, time, joint]. Never differentiate across overlapping windows.
    angles = torch.stack((truth[..., :6], pred[..., :6])).double().rad2deg()
    jerk = torch.diff(angles, n=3, dim=2) * fps**3
    squared = jerk.square()
    per_joint = squared.mean((1, 2)).sqrt().cpu().numpy()
    per_time = squared.mean((1, 3)).sqrt().cpu().numpy()
    rms = squared.mean((1, 2, 3)).sqrt()
    fig = Figure(figsize=(11, 4.2), layout="constrained")
    left, right = fig.subplots(1, 2)
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8f0")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylabel("RMS jerk (deg/s³)")
    names = [f"J{i}" for i in range(1, 7)]
    times = np.arange(jerk.shape[2])
    for i, (name, color) in enumerate((("Target", "#607fa2"), ("EMA", "#008476"))):
        left.bar(
            np.arange(6) + (i - 0.5) * 0.38,
            per_joint[i],
            width=0.38,
            color=color,
            label=name,
        )
        right.plot(times, per_time[i], marker="o", color=color)
    left.set_xticks(np.arange(6), names)
    left.margins(y=0.22)
    left.legend(loc="upper center", ncols=2, frameon=False)
    right.set_xticks(times, [f"{t}–{t + 3}" for t in times])
    right.set_xlabel("Four consecutive action indices")
    fig.suptitle(f"Joint target jerk  /  {fps} Hz  /  {len(pred)} held-out windows")
    fig.savefig(path, dpi=120)
    return {
        "val/joint_jerk_rms": rms[1].item(),
        "val/joint_jerk_gt_rms": rms[0].item(),
        "val/joint_jerk_p95": torch.quantile(jerk[1].abs(), 0.95).item(),
    }


@torch.no_grad()
def evaluate(policy, pre, post, validation, workspace, run, plot, jerk_plot=None):
    count = min(len(validation), run["val_windows"] or len(validation))
    indices = np.linspace(0, len(validation) - 1, count, dtype=int)
    loader = DataLoader(
        Subset(validation, indices.tolist()), batch_size=run["batch_size"]
    )
    predictions, targets = [], []
    loss_sum = mse_sum = 0.0
    policy.eval()
    # Reuse noise and times across validations without perturbing training RNG.
    device = torch.device(policy.config.device)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(run["seed"] + 1)
        for batch in loader:
            inputs = pre(batch)
            loss, _ = policy(inputs)
            steps = policy.config.n_action_steps
            chunk = policy.predict_action_chunk(inputs)[:, :steps]
            n = len(chunk)
            loss_sum += loss.item() * n
            mse_sum += (chunk - inputs["action"][:, :steps]).square().mean().item() * n
            predictions.append(post(chunk).cpu())
            targets.append(batch["action"][:, :steps].cpu())
    pred, truth = torch.cat(predictions), torch.cat(targets)
    metrics, pos, target_pos = physical_metrics(pred, truth, workspace)
    fps = run["sampling"]["target_action_fps"]
    plot_actions(plot, pred, truth, pos, target_pos, fps)
    if jerk_plot is not None and pred.shape[-1] == 7:
        metrics.update(plot_joint_jerk(jerk_plot, pred, truth, fps))
    return metrics | {
        "val/loss": loss_sum / count,
        "val/action_mse": mse_sum / count,
        "val/windows": count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    run = saved["run"]
    cfg = FlowDP3Config(**run["policy"], device=args.device)
    validate_pointcloud(run, cfg)
    task, _ = load_task(run["task_id"])
    sampling = sampling_for_run(run, cfg.horizon, task.directory)
    run = run | {"sampling": sampling.metadata()}
    view = PiperTrainingView.from_task_id(
        run["task_id"],
        cfg,
        datasets_root=Path(run["datasets_root"]),
        target_action_fps=sampling.target_action_fps,
        sampling_stride=sampling.sampling_stride,
    )
    data = (view.dataset.root / "meta/piper.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != run["manifest_sha256"]:
        raise ValueError("dataset manifest differs from training")
    training, validation = view.split_windows(set(run["validation"]))
    validate_stats(saved["stats"], training.fit_stats())
    manifest = json.loads(data)
    workspace = Workspace(manifest["calibration"])
    if workspace.profile["calibration_id"] != run["calibration_id"]:
        raise ValueError("calibration mismatch")
    policy = get_policy_class(cfg.type)(cfg).to(cfg.device)
    policy.load_state_dict(saved["ema"]["averages"], strict=True)
    pre, post = make_pre_post_processors(cfg, dataset_stats=saved["stats"])
    metrics = evaluate(
        policy,
        pre,
        post,
        validation,
        workspace,
        run,
        args.checkpoint.with_suffix(".png"),
        args.checkpoint.with_suffix(".joint-jerk.png"),
    )
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
