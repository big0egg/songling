"""Optional CUDA integration with local E10 checkpoints and archived RGB-D. No device IO."""

import json
import time
from collections import Counter
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from lerobot.common.piper import ACTION_EE, ACTION_NAMES, DISTANCE, STATE
from lerobot.datasets.piper.replay import observation, segments
from lerobot.datasets.piper.synchronizer import PERIOD
from lerobot.processor.piper_geometry.observation import Observation
from lerobot.robots.piper import PiperFollower, PiperObserver, PiperSDKLimits
from lerobot.robots.piper.robot_kinematic_processor import (
    MAX_TCP_RESIDUAL_DEG,
    MAX_TCP_RESIDUAL_MM,
)
from lerobot.rollout import build_rollout_context, create_strategy
from lerobot.rollout.strategies.piper_metrics import METRICS
from test_piper_checkpoint import parse


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("checkpoint", ["best_ema", "latest.pt"])
def test_held_out_e10_rollout(tmp_path, monkeypatch, checkpoint):
    """Load the real model through the normal CLI and exercise multiple RTC refills."""
    pytest.importorskip("placo")
    run = Path("outputs/pick_place-D-ee-abs-seed42").resolve()
    episode = Path("data/runs/task_000_pick_place/episode_000002")
    if not (run / checkpoint).exists() or not (episode / "frames.parquet").exists():
        pytest.skip("local pick_place E10 experiment and validation episode required")
    for name in ("run.json", "metrics.jsonl", checkpoint):
        (tmp_path / name).symlink_to(run / name)
    # Automatic latest.pt conversion must only write into the pytest directory.
    cfg = parse(tmp_path / checkpoint, monkeypatch)
    cfg.robot.output = tmp_path
    cfg.strategy.visualize = False
    cfg.strategy.gpu_geometry = False
    cfg.duration = 0
    assert cfg.robot.type == "piper_observer" and cfg.policy.action_key == ACTION_EE
    records = pq.read_table(episode / "frames.parquet").to_pylist()
    selected = max(segments(records), key=len)
    assert len(selected) >= 16
    frames = []
    shutdown = Event()
    playback = None

    def connect(robot):
        robot.root.mkdir(parents=True)
        robot.bus = SimpleNamespace(failure=None, counters={"tx_delta": 0})
        robot.sdk_limits = PiperSDKLimits()
        for row in selected:
            obs = observation(episode, robot.workspace, row)
            frames.append((obs[STATE], obs[DISTANCE]))

    def observe(robot):
        frame = next(playback, None) if playback is not None else frames[0]
        if frame is None:
            shutdown.set()
            return {}
        time.sleep(PERIOD / 1e9)
        now = time.monotonic_ns()
        robot.slot = getattr(robot, "slot", now - PERIOD) + PERIOD
        metrics = dict.fromkeys(METRICS, 0.0) | {
            "planned_ns": robot.slot,
            "depth_ns": now,
            "observation_ready_ns": now,
        }
        robot.sample = Observation(metrics, state=frame[0], vectors=frame[1])
        return {}

    denied = Mock(side_effect=AssertionError("hardware access forbidden"))
    monkeypatch.setattr(PiperFollower, "connect", denied)
    monkeypatch.setattr(PiperObserver, "connect", connect)
    monkeypatch.setattr(PiperObserver, "get_observation", observe)
    monkeypatch.setattr(PiperObserver, "send_action", denied)
    monkeypatch.setattr(PiperObserver, "_open_bus", denied)
    ctx = build_rollout_context(cfg, shutdown)
    strategy = create_strategy(cfg.strategy)
    try:
        assert ctx.data.ordered_action_keys == list(ACTION_NAMES[ACTION_EE])
        strategy.setup(ctx)
        torch.manual_seed(42)
        playback = iter(frames)
        strategy.run(ctx)
    finally:
        strategy.teardown(ctx)
    denied.assert_not_called()
    root = ctx.hardware.robot_wrapper.inner.root
    rows = [
        json.loads(s) for s in (root / "predictions.jsonl").read_text().splitlines()
    ]
    report = json.loads((root / "summary.json").read_text())
    assert len(rows) == len(selected)
    assert report["network_calls"] >= 2 and report["submitted_targets"] == 0
    solved = [r for r in rows if "ik_ms" in r]
    assert solved and any(r["status"] == "valid" for r in solved)
    for row in solved:
        assert not row["dispatch_allowed"] and np.shape(row["actions"]) == (16, 10)
        assert row["tcp"] == [step[:3] for step in row["actions"]]
        if row["status"] == "valid":
            assert len(row["limited_action"]) == 7
            assert row["ik_mm"] <= MAX_TCP_RESIDUAL_MM
            assert row["ik_deg"] <= MAX_TCP_RESIDUAL_DEG
        elif row["status"] == "ik_failed":
            assert row["limited_action"] is None and row["dispatch_error"]
    print(checkpoint, report["status"], report["latency_ms"]["ik_ms"])
    print(
        Counter(
            r["dispatch_error"].split()[0] for r in solved if r.get("dispatch_error")
        )
    )
