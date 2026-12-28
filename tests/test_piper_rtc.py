"""FlowDP3 observation windows and timed RTC tests without hardware or deployed weights."""

import time
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import draccus
import numpy as np
import pytest
import torch
import yaml
from lerobot.common.piper import ACTION_JOINT, ACTION_NAMES, DISTANCE, STATE
from lerobot.configs import RTCAttentionSchedule
from lerobot.datasets.piper.sampling import ActionSampling
from lerobot.inference import (
    ExecutionMode,
    InferenceEngineConfig,
    PiperRTCInferenceEngine,
    create_inference_engine,
    supports_rtc_inference,
    validate_local_chunk_policy,
)
from lerobot.policies import (
    FlowDP3Config,
    RTCConfig,
    get_policy_class,
    make_pre_post_processors,
)
from lerobot.policies.flowdp3.consistency import sample_actions
from lerobot.policies.rtc import RTCProcessor
from lerobot.rollout.strategies.piper_metrics import METRICS, summarize

PERIOD = 100_000_000
REPLAN_STEPS = 8
PREFIX_STEPS = 4


def rtc_config(mode: str = "rtc"):
    raw = yaml.safe_load(
        Path(f"configs/inference/piper_flowdp3_{mode}.yaml").read_text()
    )
    assert raw["strategy"]["cuda_graphs"] is False and raw["fps"] == 10
    cfg = draccus.decode(InferenceEngineConfig, raw["inference"])
    assert cfg.rtc.prefix_attention_schedule == RTCAttentionSchedule.EXP
    return cfg


def test_preview_and_execution_share_rtc_schedule() -> None:
    cfg = rtc_config()
    assert cfg == rtc_config("execute")
    assert cfg.rtc.enabled and cfg.rtc.mode == "guided"
    assert cfg.rtc.execution_horizon == PREFIX_STEPS
    assert 16 - cfg.queue_threshold == REPLAN_STEPS


def frame():
    return {STATE: np.zeros(23, np.float32), DISTANCE: np.zeros((512, 4), np.float32)}


def setup_engine(device="cpu", joint_mode="absolute", steps=1):
    config = rtc_config()
    cfg = FlowDP3Config(
        device=device,
        joint_mode=joint_mode,
        n_obs_steps=steps,
        down_dims=(8, 16, 32),
        num_points=512,
        num_inference_steps=2,
    )
    policy = get_policy_class("flowdp3")(cfg).eval().to(device)
    cfg.rtc_config = config.rtc
    policy.init_rtc_processor()
    assert supports_rtc_inference(policy)
    spec = policy.chunk_inference_spec()
    assert spec.prediction_steps == 16 and spec.execution_steps == 8
    assert ExecutionMode.RTC_GUIDED in spec.modes
    assert ExecutionMode.RTC_TRAINED not in spec.modes
    names = list(ACTION_NAMES[ACTION_JOINT])
    robot = SimpleNamespace(
        robot_type="piper_observer", action_features=dict.fromkeys(names, float)
    )
    stats = {
        key: {"mean": torch.ones(n), "std": torch.full((n,), 2.0)}
        for key, n in ((STATE, 23), ("action", 7))
    }
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    engine = create_inference_engine(
        config,
        policy=policy,
        preprocessor=pre,
        postprocessor=post,
        robot_wrapper=robot,
        dataset_features={},
        ordered_action_keys=names,
        task="pick_place",
        fps=10,
        device=device,
    )
    assert isinstance(engine, PiperRTCInferenceEngine) and not engine.dispatch_allowed()
    return policy, engine


def wait_for(engine, check):
    deadline = time.monotonic() + 5
    while not check():
        assert not engine.failed, engine.failure_traceback
        assert time.monotonic() < deadline, "RTC worker stalled"
        time.sleep(0.002)
    assert not engine.failed, engine.failure_traceback


def test_flow_direction_jacobian_and_eager_equivalence():
    cfg = FlowDP3Config(down_dims=(8, 16, 32), num_inference_steps=1, fm_eps=0.5)
    proc = RTCProcessor(rtc_config().rtc)
    cond, noise = torch.randn(1, 128), torch.randn(1, 16, 7)
    prefix = torch.ones(PREFIX_STEPS, 7)
    # At t=0.5 and v=-2x, x_clean = x + (1-t)v = 0. Its Jacobian must vanish.
    result = sample_actions(
        lambda x, t, c: -2 * x,
        cfg,
        cond,
        noise,
        rtc_processor=proc,
        prefix=prefix,
        inference_delay=2,
    )
    torch.testing.assert_close(result, torch.zeros_like(result))
    # With v=0, a positive prefix must pull toward the clean target, only within the prefix.
    guided = sample_actions(
        lambda x, t, c: 0 * x,
        cfg,
        cond,
        noise * 0,
        rtc_processor=proc,
        prefix=prefix,
        inference_delay=2,
    )
    assert (guided[:, :PREFIX_STEPS] > 0).all() and not guided[:, PREFIX_STEPS:].any()
    cfg = FlowDP3Config(num_points=512, down_dims=(8, 16, 32))
    policy = get_policy_class("flowdp3")(cfg).eval()
    batch = {k: torch.as_tensor(v)[None] for k, v in frame().items()}
    expected = policy.predict_action_chunk(batch, noise=noise)
    cfg.rtc_config = proc.rtc_config
    policy.init_rtc_processor()
    actual = policy.predict_action_chunk(batch, noise=noise)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=5e-6)
    with pytest.raises(ValueError, match="eager"):
        policy.enable_inference_graph()
    with pytest.raises(RuntimeError, match="RTC engine"):
        policy.select_action(batch)
    with pytest.raises(ValueError, match="guided"):
        get_policy_class("flowdp3")(
            FlowDP3Config(down_dims=(8, 16, 32), rtc_config=RTCConfig(mode="trained"))
        )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.gpu,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="requires CUDA"
                ),
            ],
        ),
    ],
)
def test_real_rtc_worker_warmup_and_prefix(device):
    policy, engine = setup_engine(device)
    engine.configure_warmup(3)
    if device == "cuda":
        policy.inference_events = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
    engine.start()
    engine.resume()
    try:
        for i in range(3):
            now = time.monotonic_ns()
            assert engine.tick(frame(), now, now) == "waiting"
            wait_for(
                engine,
                lambda i=i: engine._runtime.pending is None and (i < 2 or engine.ready),
            )
        assert engine.action_queue.empty()
        engine.reset()
        base = time.monotonic_ns() - (REPLAN_STEPS + 1) * PERIOD
        with torch.inference_mode():
            assert engine.tick(frame(), base, base) == "waiting"
            wait_for(engine, lambda: engine.action_queue.qsize() == 16)
            for i in range(1, REPLAN_STEPS + 1):
                t = base + i * PERIOD
                step = engine.tick(frame(), t, t)
                assert step.index == i and step.refill == (i == 1)
                assert step.actions.shape == (1, 16, 7)
                torch.testing.assert_close(step.action, step.actions[0, i])
            wait_for(engine, lambda: engine._runtime.pending is None)
            t = base + (REPLAN_STEPS + 1) * PERIOD
            step = engine.tick(frame(), t, t)
            assert step.index == 1 and step.source_ns == t - PERIOD and step.refill
            assert step.delay > 0 and torch.isfinite(step.action).all()
            if device == "cuda":
                assert step.network_ms > 0
        assert all(p.grad is None for p in policy.parameters())
    finally:
        engine.stop()


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("delay", [1, 2, 4])
@pytest.mark.parametrize("joint_mode", ["absolute", "relative"])
def test_slot_alignment_and_prefix_across_delays(delay, joint_mode, steps):
    policy, engine = setup_engine(joint_mode=joint_mode, steps=steps)
    release = Event()
    started = Event()
    base = time.monotonic_ns() - 15 * PERIOD
    now = [base]
    engine._runtime.clock = lambda: now[0] / 1e9
    draws = []

    def predict(batch, inference_delay, prev_chunk_left_over):
        if steps == 2:
            current = len(draws) * REPLAN_STEPS
            assert batch[STATE][0, :, 0].tolist() == [current - 0.5, current + 0.5]
            assert batch[DISTANCE][0, :, 0, 0].tolist() == [current - 1, current]
        draws.append((inference_delay, prev_chunk_left_over))
        if len(draws) == 2:
            started.set()
            assert release.wait(5)
        return (torch.arange(16, dtype=torch.float32) + len(draws) * 100)[
            None, :, None
        ].expand(1, 16, 7)

    def tick(i):
        now[0] = base + i * PERIOD
        observation = frame()
        observation[STATE][:] = 2 * (i + 1)
        observation[DISTANCE][:, 0] = i
        return engine.tick(observation, now[0], now[0])

    policy.predict_action_chunk = Mock(side_effect=predict)
    engine.start()
    engine.resume()
    try:
        if steps == 2:
            with pytest.raises(ValueError, match="temporal"):
                validate_local_chunk_policy(policy)
            assert tick(-1) == "waiting" and engine._runtime.pending is None
        assert tick(0) == "waiting"
        wait_for(engine, lambda: engine.action_queue.qsize() == 16)
        for i in range(1, REPLAN_STEPS + delay):
            step = tick(i)
            anchor = 2 if joint_mode == "relative" else 0
            assert step.action[0] == 2 * (100 + i) + 1 + anchor
            assert step.action[6] == 2 * (100 + i) + 1
            if i == REPLAN_STEPS:
                assert started.wait(5)
        # Guide from the first four queued actions before consuming the replan slot.
        start = 100 + REPLAN_STEPS
        indices = torch.arange(start, start + PREFIX_STEPS, dtype=torch.float32)
        expected = indices[:, None].repeat(1, 7)
        if joint_mode == "relative":
            # Each slot advances q by 2 with action std 2. Preserve the absolute gripper.
            expected[:, :6] -= REPLAN_STEPS
        torch.testing.assert_close(draws[1][1], expected)
        now[0] += 50_000_000
        release.set()
        wait_for(engine, lambda: engine._runtime.pending is None)
        step = tick(REPLAN_STEPS + delay)
        assert step.index == delay and step.refill
        anchor = 2 * (REPLAN_STEPS + 1) if joint_mode == "relative" else 0
        assert step.action[0] == 2 * (200 + delay) + 1 + anchor
        assert step.action[6] == 2 * (200 + delay) + 1
        assert step.remaining == 15 - delay and len(draws) == 2
        assert engine.dispatch_allowed() is False
    finally:
        release.set()
        engine.stop()


def test_dual_rtc_discards_history_on_reset_pause_and_gap():
    policy, engine = setup_engine(steps=2)
    base = time.monotonic_ns() - 10 * PERIOD
    policy.predict_action_chunk = Mock(return_value=torch.zeros(1, 16, 7))
    engine.start()
    engine.resume()
    try:
        for i in [0, 1, 2, 4]:
            instant = base + i * PERIOD
            assert engine.tick(frame(), instant, instant) == "waiting"
            assert engine._runtime.pending is None
            if i == 0:
                engine.reset()
            if i == 1:
                engine.pause()
                engine.resume()
        policy.predict_action_chunk.assert_not_called()
        assert engine.tick(frame(), instant + PERIOD, instant + PERIOD) == "waiting"
        wait_for(engine, lambda: engine.action_queue.qsize() == 16)
        assert (
            engine.tick(frame(), instant + 2 * PERIOD, instant + PERIOD)
            == "invalid_history"
        )
        assert engine.get_action() is None
    finally:
        engine.stop()


def test_reset_discards_inflight_and_starvation_never_replays():
    policy, engine = setup_engine()
    started, release = Event(), Event()

    def predict(batch, **kwargs):
        value = float(batch[STATE][0, 0])
        started.set()
        assert release.wait(5)
        return torch.full((1, 16, 7), value)

    policy.predict_action_chunk = Mock(side_effect=predict)
    engine.start()
    engine.resume()
    try:
        base = time.monotonic_ns() - 2 * PERIOD
        assert engine.tick(frame(), base, base) == "waiting"
        assert started.wait(5)
        engine.reset()
        new = frame()
        new[STATE][0] = 7
        base += PERIOD
        assert engine.tick(new, base, base) == "waiting"
        release.set()
        wait_for(engine, lambda: engine.action_queue.qsize() == 16)
        step = engine.tick(new, base + PERIOD, base + PERIOD)
        assert step.action[0] == 7
        engine.action_queue.clear()
        assert engine.tick(new, base + 2 * PERIOD, base + 2 * PERIOD) == "starved"
        assert not engine.dispatch_allowed()
    finally:
        release.set()
        engine.stop()


def test_metrics_use_actual_refill_and_source_latency():
    row = dict.fromkeys(METRICS, 4) | {
        "status": "valid",
        "action_index": 2,
        "refill": True,
        "planned_ns": 0,
        "ready_ns": 4_000_000,
        "trimmed_steps": 2,
        "refill_ms": 135,
        "network_ms": 120,
    }
    report = summarize([row, {"planned_ns": PERIOD, "status": "starved"}], 0)
    assert report["network_calls"] == report["queue_exhaustions"] == 1
    assert report["refill_total_ms"]["p95"] == 135 and not report["p95_under_100ms"]
    assert report["trimmed_steps"]["p50"] == 2


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mode", ["rtc", "sync"])
@pytest.mark.parametrize("steps", [1, 2])
def test_rollout_yaml_to_shadow_log_without_hardware(
    tmp_path, monkeypatch, mode, steps
):
    """Use the real CLI parser, saved processors, strategy and queue with a synthetic observer."""
    import json
    import sys

    from lerobot.configs import parser
    from lerobot.processor.piper_geometry.calibration import digest
    from lerobot.processor.piper_geometry.observation import Observation
    from lerobot.robots.piper import PiperObserver
    from lerobot.rollout.configs import RolloutConfig
    from lerobot.rollout.context import build_rollout_context
    from lerobot.rollout.strategies.piper_shadow import PiperShadowStrategy
    from test_piper_recording import fixture_workspace

    # The CLI caches paths and overrides in module globals. Scope them to this invocation.
    monkeypatch.setattr(parser, "_config_path_args", {})
    monkeypatch.setattr(parser, "_config_yaml_overrides", {})
    profile = fixture_workspace().profile
    del profile["calibration_id"]
    profile.update(
        status="demonstration",
        arm="P02",
        mapping="P01_to_P02_identity",
        tcp={"method": "nominal"},
    )
    profile["camera"]["serial"] = "offline-test"
    profile["T_E_G"][2][3] = 0.1425
    profile["calibration_id"] = digest(profile)
    workspace = tmp_path / "workspace.json"
    workspace.write_text(json.dumps(profile))
    params = {
        "ablation": "D",
        "n_obs_steps": steps,
        "joint_mode": "relative" if steps == 2 else "absolute",
        "d_sa_centers": [256, 128],
        "down_dims": [8, 16, 32],
        "num_inference_steps": 2,
    }
    cfg = FlowDP3Config(**params)
    model = get_policy_class("flowdp3")(cfg)
    folder = tmp_path / "best_ema"
    model.save_pretrained(folder)
    stats = {
        key: {"mean": torch.zeros(n), "std": torch.ones(n)}
        for key, n in ((STATE, 23), ("action", 7))
    }
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    pre.save_pretrained(folder)
    post.save_pretrained(folder)
    sampling = ActionSampling.resolve(10, cfg.horizon, n_obs_steps=steps).metadata()
    (folder / "sampling.json").write_text(json.dumps(sampling))
    (tmp_path / "run.json").write_text(
        json.dumps(
            {
                "calibration_id": profile["calibration_id"],
                "task_id": 0,
                "task": "pick_place",
                "policy": params,
                "sampling": sampling,
            }
        )
    )

    def connect(robot):
        robot.root.mkdir(parents=True)
        robot.bus = SimpleNamespace(failure=None, counters={"tx_delta": 0})
        robot.sdk_limits = SimpleNamespace(
            metadata={}, apply=lambda action: action.tolist()
        )
        robot.workspace.target_pose = lambda q: q

    def observe(robot):
        time.sleep(0.1)
        now = time.monotonic_ns()
        robot.slot = getattr(robot, "slot", now - PERIOD) + PERIOD
        row = dict.fromkeys(METRICS, 0.0) | {
            "planned_ns": robot.slot,
            "depth_ns": now,
            "observation_ready_ns": now,
        }
        robot.sample = Observation(
            row, state=np.zeros(23, np.float32), vectors=np.zeros((2048, 4), np.float32)
        )
        return {}

    monkeypatch.setattr(PiperObserver, "connect", connect)
    monkeypatch.setattr(PiperObserver, "get_observation", observe)
    monkeypatch.setattr(
        PiperObserver,
        "send_action",
        Mock(side_effect=AssertionError("unexpected dispatch")),
    )
    source = (
        "configs/inference/piper_flowdp3" + ("_rtc" if mode == "rtc" else "") + ".yaml"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lerobot-rollout",
            f"--config_path={source}",
            f"--policy.path={folder}",
            f"--robot.workspace={workspace}",
            f"--robot.output={tmp_path}",
            "--strategy.visualize=false",
            "--strategy.gpu_geometry=false",
            "--duration=2.0",
        ],
    )

    @parser.wrap()
    def parse(cfg: RolloutConfig):
        return cfg

    rollout = parse()
    ctx = build_rollout_context(rollout, Event())
    strategy = PiperShadowStrategy(rollout.strategy)
    try:
        strategy.setup(ctx)
        strategy.run(ctx)
    finally:
        strategy.teardown(ctx)
    PiperObserver.send_action.assert_not_called()
    root = ctx.hardware.robot_wrapper.inner.root
    assert json.loads((root / "metadata.json").read_text())["sa_centers"] == [256, 128]
    rows = [
        json.loads(line)
        for line in (root / "predictions.jsonl").read_text().splitlines()
    ]
    valid = [row for row in rows if row["status"] == "valid"]
    assert len(valid) >= 8 and all(not row["dispatch_allowed"] for row in rows)
    assert all(len(r["actions"]) == (16 if mode == "rtc" else 8) for r in valid)
    report = json.loads((root / "summary.json").read_text())
    assert report["network_calls"] >= 2
    assert (root / "predictions.parquet").is_file()
