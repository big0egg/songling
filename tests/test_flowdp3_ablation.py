"""Offline sweep, checkpoint and comparison tests using two simulated PiPER recordings."""

import json
import sys
from pathlib import Path

import pytest
import torch
from lerobot.common.piper import CLOUD, DISTANCE, STATE
from lerobot.datasets.piper import PiperTrainingView, load_task
from lerobot.datasets.piper.replay import export
from lerobot.policies import FlowDP3Config
from lerobot.processor.piper_geometry.calibration import Workspace, digest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    from test_piper_recording import fixture_workspace, record

    root = tmp_path_factory.mktemp("ablation")
    task, _ = load_task(0)
    profile = fixture_workspace(512).profile
    profile.pop("calibration_id")
    profile.update(
        status="demonstration",
        arm="P02",
        tcp={"method": "nominal"},
        mapping="P01_to_P02_identity",
    )
    profile["camera"]["serial"] = "offline-fixture"
    profile["T_E_G"][2][3] = 0.1425
    workspace = Workspace(profile | {"calibration_id": digest(profile)})
    raw = [root / f"episode_{i:06d}" for i in (1, 2)]
    for path in raw:
        record(path, n=20, workspace=workspace, task=task)
    export(raw, root / task.directory)
    return root


def test_window_alignment_and_cache_audit(exported):
    windows = {}
    for group in "ABCD":
        cfg = FlowDP3Config(ablation=group, num_points=512)
        view = PiperTrainingView.from_task_id(0, cfg, datasets_root=exported)
        train, val = view.split_windows({"episode_000002"})
        assert set(train.data) == {STATE, cfg.cloud_key, "action"}
        assert len(train) == len(val) == 2
        windows[group] = (train.starts, val.starts)
        if group in "BD":
            corrupted = {k: v.clone() for k, v in train.data.items()}
            corrupted[DISTANCE][0, 1] = corrupted[DISTANCE][0, 0]
            with pytest.raises(ValueError, match="inconsistent XYZ"):
                view._check_geometry(corrupted)
        else:
            assert CLOUD in train.data and DISTANCE not in train.data
    assert all(pair == windows["A"] for pair in windows.values())


@pytest.fixture
def single_thread():
    # Avoid changes in floating-point reduction order between the two CPU runs.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("action,label", [("action_joint", "J7"), ("action_ee", "E10")])
def test_sweep_resume_and_summary(
    exported, tmp_path, monkeypatch, single_thread, action, label
):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import eval_flowdp3
    import summarize_ablation
    import train_ablation

    config = tmp_path / "tiny.yaml"
    config.write_text(
        "num_points: 512\ndown_dims: [8, 16, 32]\nnum_inference_steps: 1\n"
    )
    args = [
        "train_ablation",
        "--datasets-root",
        str(exported),
        "--device",
        "cpu",
        "--action-key",
        action,
        "--config",
        str(config),
        "--batch-size",
        "1",
        "--steps",
        "2",
        "--wandb-mode",
        "disabled",
    ]

    def run(output, *extra):
        monkeypatch.setattr(sys, "argv", [*args, "--output", str(output), *extra])
        train_ablation.train_groups(train_ablation.arguments(sweep=True))

    root = tmp_path / "runs"
    folder = root / "pick_place" / label
    run(root, "--groups", "A", "C", "--stop-after", "1")
    with pytest.raises(ValueError, match="incomplete"):
        summarize_ablation.summarize(folder, ["A"], 42)
    with pytest.raises(FileExistsError):
        run(root)
    run(root, "--resume")
    rows = summarize_ablation.summarize(folder, list("ABCD"), 42)
    assert [r["group"] for r in rows] == list("ABCD")
    assert all(
        r["final_step"] == r["best_step"] == 2 and r["action"] == action for r in rows
    )
    run(root, "--resume", "--groups", "C")
    run(tmp_path / "continuous", "--groups", "C")
    resumed = folder / "C/seed_42/latest.pt"
    actual = torch.load(resumed, weights_only=True)
    expected = torch.load(
        tmp_path / "continuous/pick_place" / label / "C/seed_42/latest.pt",
        weights_only=True,
    )
    for key in ("model", "ema", "optimizer", "cpu_rng", "sampler_rng", "best"):
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
    monkeypatch.setattr(sys, "argv", ["eval_flowdp3", str(resumed)])
    eval_flowdp3.main()
    assert resumed.with_suffix(".png").is_file()
    with pytest.raises(ValueError, match="settings differ"):
        run(root, "--resume", "--groups", "C", "--batch-size", "2")
    meta = folder / "C/seed_42/run.json"
    meta.write_text(
        json.dumps(json.loads(meta.read_text()) | {"manifest_sha256": "different"})
    )
    with pytest.raises(ValueError, match="settings differ"):
        summarize_ablation.summarize(folder, ["A", "C"], 42)

    if label == "J7":
        # Simulate the original run schema to exercise strict D checkpoint recovery.
        legacy = tmp_path / "legacy"
        run(legacy, "--groups", "D", "--stop-after", "1")
        checkpoint = legacy / "pick_place/J7/D/seed_42/latest.pt"
        saved = torch.load(checkpoint, weights_only=True)
        for key in ("pointcloud", "encoder_seed", "encoder_parameters", "val_every"):
            del saved["run"][key]
        torch.save(saved, checkpoint)
        run(legacy, "--resume", "--groups", "D")
        result = torch.load(checkpoint, weights_only=True)
        baseline = torch.load(folder / "D/seed_42/latest.pt", weights_only=True)
        torch.testing.assert_close(result["ema"], baseline["ema"], atol=0, rtol=0)


def test_checkpoint_contract(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from eval_flowdp3 import validate_pointcloud

    cfg = FlowDP3Config(ablation="D")
    validate_pointcloud({}, cfg)
    with pytest.raises(ValueError, match="Legacy"):
        validate_pointcloud({}, FlowDP3Config(ablation="B"))
    with pytest.raises(ValueError, match="version"):
        validate_pointcloud(
            {"pointcloud": FlowDP3Config(ablation="C").pointcloud_contract}, cfg
        )
