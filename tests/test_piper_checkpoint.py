"""Offline coverage of the local latest.pt -> last_ema rollout path."""

import json
import sys
from pathlib import Path

import pytest
import torch
from lerobot.configs import parser
from lerobot.datasets.piper.sampling import ActionSampling
from lerobot.policies import FlowDP3Config, get_policy_class
from lerobot.rollout import RolloutConfig
from lerobot.rollout.piper_checkpoint import prepare_last_ema
from lerobot.rollout.strategies.piper import validate_execution
from lerobot.rollout.strategies.piper_shadow import _validate_statistics
from safetensors.torch import load_file


def snapshot(root, mode="absolute", step=20, *, action_key="action_joint", steps=1):
    params = {"down_dims": [8, 16, 32], "n_obs_steps": steps}
    if action_key != "action_joint":
        params["action_key"] = action_key
    if mode == "relative":
        params["joint_mode"] = mode
    config = FlowDP3Config(**params)
    run = {
        "policy": params,
        "task_id": 0,
        "pointcloud": config.pointcloud_contract,
        "sampling": ActionSampling.resolve(
            10, config.horizon, n_obs_steps=steps
        ).metadata(),
    }
    (root / "run.json").write_text(json.dumps(run))
    stats = {
        name: {"mean": torch.arange(n).float(), "std": torch.ones(n)}
        for name, n in (("observation.state", 23), ("action", config.action_dim))
    }
    raw = get_policy_class("flowdp3")(config).state_dict()
    ema = {key: value + 1 for key, value in raw.items()}
    saved = {
        "run": run,
        "stats": stats,
        "model": raw,
        "step": step,
        "ema": {"num_updates": step, "averages": ema},
    }
    torch.save(saved, root / "latest.pt")
    return saved


def parse(path, monkeypatch, *, execute=False):
    name = "execute" if execute else "rtc"
    monkeypatch.setattr(parser, "_config_path_args", {})
    monkeypatch.setattr(parser, "_config_yaml_overrides", {})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-rollout",
            f"--config_path=configs/inference/piper_flowdp3_{name}.yaml",
            f"--policy.path={path}",
        ],
    )

    @parser.wrap()
    def parse_only(cfg: RolloutConfig):
        return cfg

    return parse_only()


def test_e10_snapshot_uses_ten_action_statistics(tmp_path, monkeypatch):
    saved = snapshot(tmp_path, action_key="action_ee")
    cfg = parse(tmp_path / "latest.pt", monkeypatch, execute=True)
    assert not cfg.robot.allow_motion and cfg.robot.ee_speed_percent == 100
    assert cfg.robot.home_speed_percent == 10
    assert cfg.policy.action_key == "action_ee" and cfg.policy.action_dim == 10
    folder = tmp_path / "last_ema"
    _validate_statistics(folder, "absolute", "action_ee")
    with pytest.raises(ValueError, match="action shape"):
        _validate_statistics(folder, "absolute", "action_joint")
    with pytest.raises(ValueError, match="absolute TCP"):
        _validate_statistics(folder, "relative", "action_ee")
    torch.testing.assert_close(
        load_file(folder / "model.safetensors"),
        saved["ema"]["averages"],
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("mode", ["absolute", "relative"])
@pytest.mark.parametrize("steps", [1, 2])
def test_last_is_exact_ema_with_own_processors_and_validation(
    tmp_path, monkeypatch, mode, steps
):
    saved = snapshot(tmp_path, mode, steps=steps)
    best = tmp_path / "best_ema"
    best.mkdir()
    (best / "evaluation.json").write_text('{"step":10,"val/action_mse":0.1}')
    (tmp_path / "metrics.jsonl").write_text(
        '{"step":10,"val/action_mse":0.1}\n{"step":20,"val/action_mse":0.2}\n{"step":21}\n'
    )
    cfg = parse(tmp_path / "latest.pt", monkeypatch)
    folder = tmp_path / "last_ema"
    assert Path(cfg.policy.pretrained_path) == folder
    assert cfg.policy.joint_mode == mode
    assert cfg.policy.n_obs_steps == steps
    _validate_statistics(folder, mode, n_obs_steps=steps)
    if steps == 2 and mode == "relative":
        with pytest.raises(ValueError, match="current frame"):
            _validate_statistics(folder, mode, n_obs_steps=1)
    weights = load_file(folder / "model.safetensors")
    torch.testing.assert_close(weights, saved["ema"]["averages"], rtol=0, atol=0)
    assert (
        json.loads((folder / "sampling.json").read_text()) == saved["run"]["sampling"]
    )
    assert json.loads((folder / "evaluation.json").read_text()) == {
        "step": 20,
        "val/action_mse": 0.2,
    }
    assert json.loads((best / "evaluation.json").read_text())["step"] == 10
    monkeypatch.setattr(
        "lerobot.rollout.piper_checkpoint._export", lambda *_: pytest.fail("cache miss")
    )
    execution = parse(folder, monkeypatch, execute=True)
    assert Path(execution.policy.pretrained_path) == folder
    assert execution.robot.allow_motion is False
    execution.robot.allow_motion = True
    monkeypatch.setattr(
        "lerobot.rollout.strategies.piper.validate_policy", lambda _: (None, 1)
    )
    assert validate_execution(execution) == (None, 1)
    (folder / "evaluation.json").write_text((best / "evaluation.json").read_text())
    with pytest.raises(ValueError, match="validation step"):
        validate_execution(execution)


def test_step_change_and_missing_validation_do_not_reuse_a_score(tmp_path, monkeypatch):
    snapshot(tmp_path)
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text('{"step":20,"val/action_mse":0.1}\n')
    folder = prepare_last_ema(tmp_path / "last_ema")
    assert (folder / "evaluation.json").is_file()
    snapshot(tmp_path, step=30)
    cfg = parse(tmp_path / "latest.pt", monkeypatch, execute=True)
    assert json.loads((folder / "source.json").read_text())["step"] == 30
    assert not (folder / "evaluation.json").exists()
    cfg.robot.allow_motion = True
    monkeypatch.setattr(
        "lerobot.rollout.strategies.piper.validate_policy", lambda _: (None, 1)
    )
    with pytest.raises(FileNotFoundError, match="metrics.jsonl"):
        validate_execution(cfg)
    metrics.write_text('{"step":30,"val/action_mse":0.3}\n')
    prepare_last_ema(tmp_path / "latest.pt")
    assert validate_execution(cfg) == (None, 1)


@pytest.mark.parametrize(
    "failure", ["step", "run", "missing", "nan", "stats", "foreign"]
)
def test_invalid_snapshot_does_not_publish_or_overwrite(tmp_path, failure):
    saved = snapshot(tmp_path)
    checkpoint = tmp_path / "latest.pt"
    target = tmp_path / "last_ema"
    if failure == "foreign":
        target.mkdir()
        (target / "keep").write_text("user file")
        with pytest.raises(FileExistsError, match="unmanaged"):
            prepare_last_ema(checkpoint)
        assert (target / "keep").read_text() == "user file"
        return
    prepare_last_ema(checkpoint)
    original = (target / "source.json").read_bytes()
    if failure == "step":
        saved["step"] += 1
    elif failure == "run":
        saved["run"]["task_id"] = 1
    elif failure == "missing":
        saved["ema"]["averages"].popitem()
    elif failure == "stats":
        saved["stats"]["action"]["std"].zero_()
    else:
        next(iter(saved["ema"]["averages"].values())).fill_(float("nan"))
    torch.save(saved, checkpoint)
    with pytest.raises((ValueError, RuntimeError)):
        prepare_last_ema(checkpoint)
    assert (target / "source.json").read_bytes() == original
    assert not list(tmp_path.glob(".last_ema-*"))


def test_deployed_last_and_best_load_without_training_checkpoint(tmp_path, monkeypatch):
    snapshot(tmp_path)
    source = tmp_path / "latest.pt"
    folder = prepare_last_ema(source)
    source.unlink()
    assert Path(parse(folder, monkeypatch).policy.pretrained_path) == folder
    best = tmp_path / "best_ema"
    best.mkdir()
    (best / "config.json").write_bytes((folder / "config.json").read_bytes())
    assert Path(parse(best, monkeypatch).policy.pretrained_path) == best
    with pytest.raises(FileNotFoundError):
        parse(source, monkeypatch)


def test_concurrent_changes_keep_old_export(tmp_path, monkeypatch):
    from lerobot.rollout import piper_checkpoint

    snapshot(tmp_path)
    source = tmp_path / "latest.pt"
    folder = prepare_last_ema(source)
    snapshot(tmp_path, step=30)
    export = piper_checkpoint._export

    def add_file(*args):
        step = export(*args)
        (folder / "keep").write_text("user file")
        return step

    monkeypatch.setattr(piper_checkpoint, "_export", add_file)
    with pytest.raises(RuntimeError, match="changed during export"):
        prepare_last_ema(source)
    assert (folder / "keep").read_text() == "user file"
    assert json.loads((folder / "source.json").read_text())["step"] == 20
