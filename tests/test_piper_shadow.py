"""Offline regression tests for the online-only PiPER shadow strategy."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from lerobot.datasets.piper.sampling import ActionSampling
from lerobot.inference import SyncInferenceConfig
from lerobot.policies import FlowDP3Config
from lerobot.robots import make_robot_from_config
from lerobot.robots.piper.observer import (
    PiperObserver,
    PiperObserverConfig,
    _warmup_rgbd,
)
from lerobot.rollout.configs import BaseStrategyConfig, PiperShadowStrategyConfig
from lerobot.rollout.strategies.factory import create_strategy
from lerobot.rollout.strategies.piper_metrics import METRICS, _plot, summarize
from lerobot.rollout.strategies.piper_shadow import PiperShadowStrategy, validate_shadow
from lerobot.scripts.piper_monitor import _link
from lerobot.scripts.piper_record import PassiveLog


@pytest.mark.parametrize(
    "glitch", [None, "stale_depth", "future_rgb", "duplicate", "domain", "clock"]
)
def test_camera_warmup_uses_consecutive_fresh_pairs(glitch, monkeypatch):
    from lerobot.cameras.realsense.rgbd_stream import HostClock
    from test_piper_recording import fake_frameset

    frames = fake_frameset(0)
    rgb, depth = frames.get_color_frame(), frames.get_depth_frame()
    index = 0

    def read(_timeout):
        nonlocal index
        index += 1
        for sensor in (rgb, depth):
            sensor.get_frame_timestamp_domain.return_value = (
                "timestamp_domain.global_time"
            )
            sensor.get_timestamp.return_value = index * 33.0
            sensor.get_frame_number.return_value = index
        if index <= 60 or (index == 89 and glitch == "stale_depth"):
            depth.get_timestamp.return_value -= 500
        if index == 89:
            if glitch == "future_rgb":
                rgb.get_timestamp.return_value += 100
            elif glitch == "duplicate":
                rgb.get_frame_number.return_value -= 1
            elif glitch == "domain":
                depth.get_frame_timestamp_domain.return_value = "hardware_clock"
        return frames

    def now():
        t = index * 33_000_000 + 31_000_000
        step = 3_000_000 if index >= 89 and glitch == "clock" else 0
        return HostClock(t + step, t)

    monkeypatch.setattr(HostClock, "now", staticmethod(now))
    clock, count = _warmup_rgbd(SimpleNamespace(wait_for_frames=read))
    assert clock == now()
    assert count == index == (119 if glitch else 90)


def test_camera_warmup_timeout_closes_camera_before_can(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from lerobot.cameras.realsense.rgbd_stream import HostClock

    robot = PiperObserver(PiperObserverConfig(output=tmp_path))
    robot.workspace = SimpleNamespace(camera={"serial": "fake"})
    robot._open_bus = Mock(side_effect=AssertionError("unexpected CAN access"))
    closed = Mock()
    ticks = iter(range(0, 11_000_000_000, 100_000_000))

    @contextmanager
    def camera(_serial):
        empty = SimpleNamespace(
            get_color_frame=lambda: None, get_depth_frame=lambda: None
        )
        pipe = SimpleNamespace(wait_for_frames=lambda timeout: empty)
        try:
            yield pipe, robot.workspace.camera
        finally:
            closed()

    monkeypatch.setattr("calibration.d435i.camera", camera)
    monkeypatch.setattr("lerobot.scripts.piper_monitor._link", Mock())
    monkeypatch.setattr("lerobot.robots.piper.observer.PiperSDKLimits", Mock())
    monkeypatch.setattr(
        HostClock, "now", staticmethod(lambda: HostClock(0, next(ticks)))
    )
    with pytest.raises(TimeoutError, match="missing RGB-D pair"):
        robot.connect()
    robot._open_bus.assert_not_called()
    closed.assert_called_once()
    assert not robot.is_connected


def config():
    return SimpleNamespace(
        robot=PiperObserverConfig(),
        strategy=PiperShadowStrategyConfig(),
        inference=SyncInferenceConfig(),
        teleop=None,
        planner=None,
        return_to_initial_position=False,
        interpolation_multiplier=1,
        use_torch_compile=False,
        rename_map={},
        fps=10,
        duration=1,
        policy=None,
    )


@pytest.mark.parametrize(
    "flag,value",
    [
        ("strategy", BaseStrategyConfig()),
        ("robot", None),
        ("teleop", object()),
        ("planner", object()),
        ("return_to_initial_position", True),
        ("inference", object()),
        ("fps", 30),
        ("use_torch_compile", True),
    ],
)
def test_reject_unsafe_or_incompatible_pair_before_access(flag, value):
    cfg = config()
    setattr(cfg, flag, value)
    with pytest.raises(ValueError, match="together|shadow requires"):
        validate_shadow(cfg)


def test_checkpoint_clock_checked_before_access(tmp_path, monkeypatch):
    cfg = config()
    cfg.policy = FlowDP3Config(ablation="D", num_points=2048)
    folder = tmp_path / "best_ema"
    folder.mkdir()
    cfg.policy.pretrained_path = folder
    run = {
        "policy": {"n_obs_steps": 1},
        "task": "pick_place",
        "task_id": 0,
        "calibration_id": "offline",
    }
    path = tmp_path / "run.json"
    path.write_text(json.dumps(run))
    with pytest.raises(ValueError, match="legacy checkpoint"):
        validate_shadow(cfg)
    slow = ActionSampling.resolve(10, 16, target_action_fps=5).metadata()
    path.write_text(json.dumps(run | {"sampling": slow}))
    with pytest.raises(ValueError, match="5 Hz differs from rollout 10 Hz"):
        validate_shadow(cfg)

    correct = ActionSampling.resolve(30, 16, target_action_fps=10).metadata()
    path.write_text(json.dumps(run | {"sampling": correct}))
    with pytest.raises(ValueError, match="sampling.json"):
        validate_shadow(cfg)
    sidecar = folder / "sampling.json"
    sidecar.write_text(json.dumps(slow))
    with pytest.raises(ValueError, match="sampling.json"):
        validate_shadow(cfg)

    # Current recording settings are independent of a model trained for 10 Hz.
    sidecar.write_text(json.dumps(correct))
    cfg.device = "cuda"
    cfg.robot.workspace = tmp_path / "workspace.json"
    cfg.robot.workspace.write_text("{}")
    from lerobot.rollout.strategies import piper_shadow

    task, recording = piper_shadow.load_task(0)
    monkeypatch.setattr(
        piper_shadow, "load_task", lambda _: (task, recording | {"fps": 30})
    )
    ws = Mock(profile={"calibration_id": "offline"})
    ws.geometry.num_points = 2048
    monkeypatch.setattr(piper_shadow, "Workspace", lambda _: ws)
    monkeypatch.setattr(
        piper_shadow,
        "_validate_statistics",
        lambda folder, joint_mode, action_key, n_obs_steps: None,
    )
    monkeypatch.setattr(piper_shadow.torch.cuda, "is_available", lambda: True)
    assert validate_shadow(cfg) == (ws, recording["max_sync_ms"])
    cfg.policy.joint_mode = "relative"
    with pytest.raises(ValueError, match="policy differs"):
        validate_shadow(cfg)


def test_registry_and_no_motion():
    cfg = config()
    robot = make_robot_from_config(cfg.robot)
    assert isinstance(robot, PiperObserver) and not robot.is_connected
    assert not robot.supports_position_hold and not robot.supports_command_hold
    assert isinstance(create_strategy(cfg.strategy), PiperShadowStrategy)
    with pytest.raises(PermissionError):
        robot.send_action({})
    robot._publish((1, 2))
    robot._publish((2, 3))
    assert robot._pending.get_nowait() == (2, 3) and robot.overwritten == 1


def link(mode=None):
    info = {"state": "ERROR-ACTIVE", "bittiming": {"bitrate": 1_000_000}}
    if mode:
        info["ctrlmode"] = [mode]
    return {
        "ifname": "can0",
        "ifindex": 3,
        "link_type": "can",
        "flags": ["UP"],
        "linkinfo": {"info_data": info},
        "stats64": {
            "tx": {"packets": 0},
            "rx": {"packets": 1, "dropped": 0, "errors": 0},
        },
    }


@pytest.mark.parametrize(
    "mode,single,valid",
    [
        (None, False, False),
        (None, True, True),
        ("LISTEN-ONLY", True, False),
        ("LISTEN-ONLY", False, True),
        ("LOOPBACK", True, False),
    ],
)
def test_mode_is_explicit(mode, single, valid):
    with patch(
        "lerobot.scripts.piper_monitor.subprocess.run",
        return_value=SimpleNamespace(stdout=json.dumps([link(mode)])),
    ):
        if valid:
            assert _link("can0", single_arm=single)["ifindex"] == 3
        else:
            with pytest.raises(RuntimeError):
                _link("can0", single_arm=single)


def test_single_arm_rejects_p01_and_tx(tmp_path):
    after = link()
    after["stats64"]["tx"]["packets"] = 1
    with patch("lerobot.scripts.piper_record._link", side_effect=[link(), after]):
        bus = PassiveLog(tmp_path, "can0", 0, single_arm=True)
        bus.decoder = Mock()
        bus.decoder.read.return_value = iter([SimpleNamespace(target=True)])
        bus.proc = SimpleNamespace(stdout=[])
        bus._receive()
        assert "P01" in str(bus.failure)
        with pytest.raises(RuntimeError, match="TX"):
            bus._check()


def test_teardown_does_not_home_even_if_stop_fails():
    strategy = PiperShadowStrategy(config().strategy)
    strategy._engine = Mock()
    strategy._engine.stop.side_effect = RuntimeError("interrupted")
    strategy.preview = strategy.log = None
    ctx = Mock()
    with pytest.raises(RuntimeError):
        strategy.teardown(ctx)
    wrapper = ctx.hardware.robot_wrapper
    wrapper.inner.disconnect.assert_called_once()
    wrapper.send_action.assert_not_called()
    wrapper.inner.send_action.assert_not_called()
    wrapper.hold.assert_not_called()


def test_percentiles_include_late_samples_and_count_gaps(tmp_path):
    def row(slot, status, latency):
        return dict.fromkeys(METRICS, latency) | {
            "planned_ns": slot * 100_000_000,
            "ready_ns": slot * 100_000_000 + latency * 1_000_000,
            "status": status,
            "state": [0.0] * 23,
            "tcp": [[0.1, 0.1, 0.1]] * 8,
        }

    valid, late = row(0, "valid", 80), row(3, "expired", 160)
    stats = summarize(
        [
            valid,
            {
                "planned_ns": 100_000_000,
                "status": "invalid",
                "error": "missing_frameset",
            },
            late,
        ],
        1,
    )
    assert stats["measured"] == 2 and stats["missing_slots"] == 1
    assert (
        stats["latency_ms"]["total_ms"]["p50"] == 120 and not stats["p95_under_100ms"]
    )
    _plot(tmp_path, [valid, late])
    assert (tmp_path / "trajectory.png").stat().st_size > 0 and (
        tmp_path / "latency.png"
    ).stat().st_size > 0
    assert not summarize([], 0)["p95_under_100ms"]
