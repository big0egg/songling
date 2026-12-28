"""Offline sweep, checkpoint and comparison tests using two simulated PiPER recordings."""

import json
import sys
from pathlib import Path
from unittest.mock import Mock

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
    return make_export(tmp_path_factory.mktemp("ablation"), 20)


def make_export(root, frames):
    from test_piper_recording import fixture_workspace, record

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
        record(path, n=frames, workspace=workspace, task=task)
    export(raw, root / task.directory)
    return root


def test_dual_frame_alignment(exported):
    cfg = FlowDP3Config(n_obs_steps=2, joint_mode="relative", num_points=512)
    view = PiperTrainingView.from_task_id(0, cfg, datasets_root=exported)
    train, val = view.split_windows({"episode_000002"})
    assert len(train) == len(val) == 1
    for windows in (train, val):
        anchor = windows.starts[0]
        row = windows[0]
        for k in (STATE, DISTANCE):
            torch.testing.assert_close(row[k], windows.data[k][anchor - 1 : anchor + 1])
            torch.testing.assert_close(row[k], view[anchor][k])
        torch.testing.assert_close(
            row["action"], windows.data["action"][anchor : anchor + 16]
        )
        torch.testing.assert_close(row["action"], view[anchor]["action"])
    stats = train.fit_stats()
    torch.testing.assert_close(stats[STATE]["mean"], train[0][STATE].mean(0))
    torch.testing.assert_close(
        stats["action"]["mean"][:6],
        (train[0]["action"][:, :6] - train[0][STATE][-1, :6]).mean(0),
    )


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


@pytest.mark.parametrize("sweep", [False, True])
def test_training_schedule_defaults(monkeypatch, sweep):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import train_flowdp3

    monkeypatch.setattr(sys, "argv", ["train"])
    args = train_flowdp3.arguments(sweep=sweep)
    assert (args.steps, args.val_every, args.save_every) == (50_000, 5_000, 5_000)
    assert args.joint_mode == "absolute"
    monkeypatch.setattr(
        sys, "argv", ["train", "--action-key", "action_ee", "--joint-mode", "relative"]
    )
    with pytest.raises(SystemExit):
        train_flowdp3.arguments(sweep=sweep)


def test_joint_jerk_is_window_local_in_physical_units(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import eval_flowdp3
    from wandb_logger import RunLogger

    # q(t) = t^3 degrees gives constant jerk of 6 deg/s³ at any sample rate.
    fps = 5
    t = torch.arange(8, dtype=torch.float64) / fps
    pred = torch.zeros(2, 8, 7, dtype=torch.float64)
    pred[..., :6] = torch.deg2rad(t**3)[:, None]
    pred[1, :, :6] += 5
    pred[:, 1, 6] = 20
    path = tmp_path / "joint-jerk.png"
    metrics = eval_flowdp3.plot_joint_jerk(path, pred, torch.zeros_like(pred), fps)
    assert metrics == pytest.approx(
        {"val/joint_jerk_rms": 6, "val/joint_jerk_gt_rms": 0, "val/joint_jerk_p95": 6}
    )
    assert path.is_file()
    logger = RunLogger(tmp_path, "disabled", {}, None)
    logger.run = Mock()
    wandb = Mock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    logger.log(5000, metrics, jerk_plot=path)
    wandb.Image.assert_called_once_with(str(path))
    logger.run.log.assert_called_once_with(
        metrics | {"val/joint_jerk": wandb.Image.return_value}, step=5000
    )


@pytest.mark.parametrize(
    "action,mode", [("action_joint", "relative"), ("action_ee", "absolute")]
)
def test_dual_frame_train_eval_export(
    exported, tmp_path, monkeypatch, single_thread, action, mode
):
    import yaml
    from lerobot.rollout.piper_checkpoint import prepare_last_ema

    monkeypatch.syspath_prepend(str(SCRIPTS))
    import eval_flowdp3
    import train_flowdp3

    params = yaml.safe_load(Path("configs/train/pick_place.yaml").read_text())
    assert params["n_obs_steps"] == 2 and params["d_sa_centers"] == [256, 128]
    params.update(num_points=512, down_dims=[8, 16, 32], num_inference_steps=1)
    config = tmp_path / "pair.yaml"
    config.write_text(yaml.safe_dump(params))
    root = tmp_path / "run"
    args = [
        "train",
        "--config",
        str(config),
        "--datasets-root",
        str(exported),
        "--output",
        str(root),
        "--device",
        "cpu",
        "--batch-size",
        "1",
        "--wandb-mode",
        "disabled",
        "--steps",
        "2",
        "--action-key",
        action,
        "--joint-mode",
        mode,
    ]
    for extra in (["--stop-after", "1"], ["--resume"]):
        monkeypatch.setattr(sys, "argv", args + extra)
        train_flowdp3.train(train_flowdp3.arguments())
    latest = root / "latest.pt"
    monkeypatch.setattr(sys, "argv", ["eval", str(latest)])
    eval_flowdp3.main()
    for folder in (root / "best_ema", prepare_last_ema(latest)):
        cfg = FlowDP3Config.from_pretrained(folder)
        assert cfg.n_obs_steps == 2 and cfg.d_sa_centers == (256, 128)
        plan = json.loads((folder / "sampling.json").read_text())
        assert plan["observation_offsets"] == [-1, 0]
        assert plan["action_offsets"] == list(range(16))


def test_validation_between_checkpoints(exported, tmp_path, monkeypatch, single_thread):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import train_flowdp3

    config = tmp_path / "tiny.yaml"
    config.write_text(
        "num_points: 512\ndown_dims: [8, 16, 32]\nnum_inference_steps: 1\n"
    )
    root = tmp_path / "run"
    args = [
        "train_flowdp3",
        "--config",
        str(config),
        "--datasets-root",
        str(exported),
        "--output",
        str(root),
        "--device",
        "cpu",
        "--batch-size",
        "1",
        "--wandb-mode",
        "disabled",
        "--steps",
        "7",
        "--val-every",
        "2",
        "--save-every",
        "5",
    ]
    scores = iter([0.5, 0.4, 0.1, 0.3, 0.2])
    validations = []
    checkpoint = root / "latest.pt"
    evaluation = root / "best_ema/evaluation.json"

    def evaluate(*args):
        return {"val/action_mse": next(scores)}

    def log(self, step, metrics, plot, jerk_plot):
        if plot:
            validations.append(step)
        if step < 5:
            assert not checkpoint.exists()
        if validations == [2, 4, 6]:
            raise InterruptedError

    monkeypatch.setattr(train_flowdp3, "evaluate", evaluate)
    monkeypatch.setattr(train_flowdp3.RunLogger, "log", log)
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(InterruptedError):
        train_flowdp3.train(train_flowdp3.arguments())
    saved = torch.load(checkpoint, weights_only=True)
    assert (saved["step"], saved["best"]) == (5, 0.4)
    best = json.loads(evaluation.read_text())
    assert (best["step"], best["val/action_mse"]) == (6, 0.1)

    monkeypatch.setattr(sys, "argv", [*args, "--resume"])
    train_flowdp3.train(train_flowdp3.arguments())
    assert validations == [2, 4, 6, 6, 7]
    final = torch.load(checkpoint, weights_only=True)
    assert (final["step"], final["best"]) == (7, 0.1)
    assert json.loads(evaluation.read_text()) == best


@pytest.mark.parametrize(
    "action,label",
    [("action_joint", "J7"), ("action_joint", "J7-REL"), ("action_ee", "E10")],
)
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

    if label == "J7-REL":
        args.extend(["--joint-mode", "relative"])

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
    assert {r["joint_mode"] for r in rows} == {
        "relative" if label == "J7-REL" else "absolute"
    }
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
    for path in (
        resumed.with_suffix(".joint-jerk.png"),
        resumed.parent / "joint-jerk-000002.png",
    ):
        assert path.is_file() == (action == "action_joint")
    with pytest.raises(ValueError, match="settings differ"):
        run(root, "--resume", "--groups", "C", "--batch-size", "2")
    meta = folder / "C/seed_42/run.json"
    legacy_run = json.loads(meta.read_text())
    legacy_run.pop("sampling")
    legacy_run.pop("save_every")
    if label != "J7-REL":
        legacy_run["policy"].pop("joint_mode")
    meta.write_text(json.dumps(legacy_run))
    mixed = summarize_ablation.summarize(folder, ["A", "C"], 42)
    assert [row["sampling_stride"] for row in mixed] == [1, 1]
    assert "sampling" not in json.loads(meta.read_text())
    meta.write_text(json.dumps(actual["run"] | {"manifest_sha256": "different"}))
    with pytest.raises(ValueError, match="settings differ"):
        summarize_ablation.summarize(folder, ["A", "C"], 42)

    if label == "J7":
        # The old D run cannot resume with single-frame FiLM weights.
        legacy = tmp_path / "legacy"
        run(legacy, "--groups", "D", "--stop-after", "1")
        checkpoint = legacy / "pick_place/J7/D/seed_42/latest.pt"
        saved = torch.load(checkpoint, weights_only=True)
        saved["run"]["policy"]["n_obs_steps"] = 2
        torch.save(saved, checkpoint)
        with pytest.raises(ValueError, match="n_obs_steps=1"):
            run(legacy, "--resume", "--groups", "D")


def test_strided_training_resume_eval_and_comparison(
    tmp_path, monkeypatch, single_thread
):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import eval_flowdp3
    import summarize_ablation
    import train_ablation

    dataset = make_export(tmp_path / "data", 35)
    config = tmp_path / "tiny.yaml"
    config.write_text(
        "num_points: 512\ndown_dims: [8, 16, 32]\nnum_inference_steps: 1\n"
        "sampling:\n  target_action_fps: 10\n  sampling_stride: auto\n"
    )
    root = tmp_path / "runs"
    folder = root / "pick_place/J7"
    experiment = folder / "A/seed_42"

    def run(group, *extra):
        args = [
            "train_ablation",
            "--groups",
            group,
            "--config",
            str(config),
            "--datasets-root",
            str(dataset),
            "--output",
            str(root),
            "--wandb-mode",
            "disabled",
            "--steps",
            "2",
            "--batch-size",
            "1",
            "--device",
            "cpu",
            *extra,
        ]
        monkeypatch.setattr(sys, "argv", args)
        train_ablation.train_groups(train_ablation.arguments(sweep=True))

    run("A", "--target-action-fps", "5", "--stop-after", "1")
    with pytest.raises(ValueError, match="sampling settings differ"):
        run("A", "--resume")
    run("A", "--target-action-fps", "5", "--sampling-stride", "2", "--resume")
    ckpt = experiment / "latest.pt"
    saved = torch.load(ckpt, weights_only=True)
    meta = json.loads((experiment / "run.json").read_text())
    assert meta == saved["run"] and "sampling" not in meta["policy"]
    assert meta["train_count"] == meta["val_count"] == 2
    assert meta["sampling"]["action_offsets"] == list(range(0, 32, 2))
    assert (
        json.loads((experiment / "best_ema/sampling.json").read_text())
        == meta["sampling"]
    )
    monkeypatch.setattr(sys, "argv", ["eval_flowdp3", str(ckpt)])
    eval_flowdp3.main()
    assert ckpt.with_suffix(".png").is_file()
    saved["stats"]["action"]["mean"][0] += 1
    torch.save(saved, ckpt)
    with pytest.raises(ValueError, match="normalization statistics"):
        eval_flowdp3.main()
    run("B")
    summary = summarize_ablation.summarize(folder, ["A"], 42)[0]
    assert (
        summary["dataset_fps"],
        summary["target_action_fps"],
        summary["sampling_stride"],
    ) == (10, 5, 2)
    with pytest.raises(ValueError, match="settings differ"):
        summarize_ablation.summarize(folder, ["A", "B"], 42)


def test_verified_legacy_resume_preserves_best_ema(
    exported, tmp_path, monkeypatch, single_thread
):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import eval_flowdp3
    import train_flowdp3

    config = tmp_path / "tiny.yaml"
    config.write_text(
        "num_points: 512\ndown_dims: [8, 16, 32]\nnum_inference_steps: 1\n"
    )
    root = tmp_path / "run"
    args = [
        "train_flowdp3",
        "--config",
        str(config),
        "--datasets-root",
        str(exported),
        "--output",
        str(root),
        "--device",
        "cpu",
        "--batch-size",
        "1",
        "--wandb-mode",
        "disabled",
        "--val-every",
        "1",
        "--steps",
        "2",
    ]
    monkeypatch.setattr(sys, "argv", [*args, "--stop-after", "1"])
    train_flowdp3.train(train_flowdp3.arguments())
    checkpoint = root / "latest.pt"
    saved = torch.load(checkpoint, weights_only=True)
    sampling = saved["run"].pop("sampling")
    saved["run"].pop("save_every")
    saved["run"]["policy"].pop("joint_mode")
    saved["best"] = 0.0  # The existing best export must not depend on a new best score.
    torch.save(saved, checkpoint)
    (root / "run.json").write_text(json.dumps(saved["run"]))
    sidecar = root / "best_ema/sampling.json"
    sidecar.unlink()
    monkeypatch.setattr(sys, "argv", ["eval_flowdp3", str(checkpoint)])
    eval_flowdp3.main()
    monkeypatch.setattr(sys, "argv", [*args, "--resume", "--joint-mode", "relative"])
    with pytest.raises(ValueError, match="settings differ"):
        train_flowdp3.train(train_flowdp3.arguments())
    monkeypatch.setattr(sys, "argv", [*args, "--resume"])
    train_flowdp3.train(train_flowdp3.arguments())
    assert json.loads(sidecar.read_text()) == sampling
    resumed = json.loads((root / "run.json").read_text())
    assert resumed["sampling"] == sampling
    assert resumed["save_every"] == 5_000
    assert resumed["policy"]["joint_mode"] == "absolute"


def test_checkpoint_contract(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from eval_flowdp3 import validate_pointcloud

    cfg = FlowDP3Config(ablation="D")
    run = {"policy": {"n_obs_steps": 1}, "pointcloud": cfg.pointcloud_contract}
    validate_pointcloud(run, cfg)
    with pytest.raises(ValueError, match="n_obs_steps"):
        validate_pointcloud({"policy": {}}, cfg)
    with pytest.raises(ValueError, match="version"):
        validate_pointcloud(
            run | {"pointcloud": FlowDP3Config(ablation="C").pointcloud_contract}, cfg
        )
