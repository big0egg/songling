"""Prepare the EMA of a local FlowDP3 training snapshot before PiPER rollout."""

import json
import logging
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from lerobot.datasets.piper import load_task
from lerobot.datasets.piper.sampling import sampling_for_run
from lerobot.policies import FlowDP3Config, get_policy_class, make_pre_post_processors

from .strategies.piper_shadow import _validate_statistics

logger = logging.getLogger(__name__)


def _validation(path: Path, step: int) -> dict | None:
    """A rolling save may fall between validations. Never borrow another step's score."""
    if not path.is_file():
        return None
    result = None
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if type(row.get("step")) is not int or row["step"] != step or "val/action_mse" not in row:
                continue
            mse = row["val/action_mse"]
            if type(mse) not in (float, int) or not math.isfinite(mse) or mse < 0:
                raise ValueError(f"invalid val/action_mse for step {step} in {path}")
            if result is not None and result["val/action_mse"] != mse:
                raise ValueError(f"conflicting validation results for step {step} in {path}")
            result = row
    return result


def _export(checkpoint: Path, folder: Path) -> int:
    # Map the training state on CPU. No optimizer allocation or randomly initialized
    # model copy is needed to serialize the EMA.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    run, step, ema = saved["run"], saved["step"], saved["ema"]
    if type(step) is not int or step <= 0 or ema["num_updates"] != step:
        raise ValueError("latest.pt step and EMA updates must agree and be positive")
    if run != json.loads((checkpoint.parent / "run.json").read_text()):
        raise ValueError("latest.pt and run.json belong to different training configurations")
    cfg = FlowDP3Config(**run["policy"])
    if run["policy"].get("n_obs_steps") != cfg.n_obs_steps or run["pointcloud"] != cfg.pointcloud_contract:
        raise ValueError("incompatible FlowDP3 observation or point cloud in latest.pt")
    task, _ = load_task(run["task_id"])
    sampling = sampling_for_run(run, cfg.horizon, task.directory)
    with torch.device("meta"):
        policy = get_policy_class(cfg.type)(cfg)
    # As in eval_flowdp3.py, missing EMA parameters must never fall back to live weights.
    policy.load_state_dict(ema["averages"], strict=True, assign=True)
    for name, value in policy.state_dict().items():
        if value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"invalid FP32 EMA tensor: {name}")
    pre, post = make_pre_post_processors(cfg, dataset_stats=saved["stats"])
    evaluation = _validation(checkpoint.parent / "metrics.jsonl", step)
    pre.save_pretrained(folder)
    post.save_pretrained(folder)
    _validate_statistics(folder, cfg.joint_mode, cfg.action_key, cfg.n_obs_steps)
    policy.save_pretrained(folder)
    (folder / "sampling.json").write_text(json.dumps(sampling.metadata(), indent=2))
    if evaluation is not None:
        (folder / "evaluation.json").write_text(json.dumps(evaluation, indent=2, allow_nan=False))
    else:
        logger.warning("No validation for latest.pt step %d in metrics.jsonl. Preview only.", step)
    return step


def _stamp(path: Path) -> list[int]:
    stat = path.stat()
    return [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _inputs(root: Path) -> dict:
    metrics = root / "metrics.jsonl"
    return {
        "latest.pt": _stamp(root / "latest.pt"),
        "run.json": _stamp(root / "run.json"),
        "metrics.jsonl": _stamp(metrics) if metrics.is_file() else None,
    }


def _files(folder: Path) -> dict:
    return {p.name: _stamp(p) for p in folder.iterdir() if p.name != "source.json"}


def prepare_last_ema(path: Path) -> Path:
    """Accept latest.pt or last_ema. Only replace an export created by this converter."""
    root = path.parent
    checkpoint, target = root / "latest.pt", root / "last_ema"
    if path == target and target.is_dir() and not checkpoint.exists():
        return target  # A previously exported directory can be deployed on its own.
    inputs = _inputs(root)
    marker = target / "source.json"
    if target.is_symlink() or (target.exists() and not marker.is_file()):
        raise FileExistsError(f"refusing to overwrite unmanaged {target}")
    previous = None
    if marker.exists():
        previous = _stamp(target)
        cached = json.loads(marker.read_text())
        files = _files(target)
        if cached.get("format") != "flowdp3-last-ema-v1" or files.keys() - cached["files"].keys():
            raise FileExistsError(f"unexpected contents in {target}")
        if cached["inputs"] == inputs and cached["files"] == files:
            logger.info("Reusing %s at step %d", target, cached["step"])
            return target

    # Keep the old export usable until all weights, processors and metadata are written.
    with TemporaryDirectory(dir=root, prefix=".last_ema-") as tmp:
        stage, old = Path(tmp) / "new", Path(tmp) / "old"
        step = _export(checkpoint, stage)
        if inputs != _inputs(root):
            raise RuntimeError(
                "FlowDP3 checkpoint or metadata changed during export. Retry with a stable run."
            )
        manifest = {"format": "flowdp3-last-ema-v1", "inputs": inputs, "step": step, "files": _files(stage)}
        (stage / marker.name).write_text(json.dumps(manifest, indent=2))
        if previous is not None:
            if _stamp(target) != previous or _files(target) != files:
                raise RuntimeError(f"{target} changed during export")
            target.rename(old)
        try:
            stage.rename(target)
        except OSError:
            if old.exists():
                old.rename(target)
            raise
    logger.info("Exported %s step %d to %s", checkpoint, step, target)
    return target
