"""Offline regression tests for the online-only PiPER shadow strategy."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from lerobot.inference import SyncInferenceConfig
from lerobot.robots import make_robot_from_config
from lerobot.robots.piper.observer import PiperObserver, PiperObserverConfig
from lerobot.rollout.configs import BaseStrategyConfig, PiperShadowStrategyConfig
from lerobot.rollout.strategies.factory import create_strategy
from lerobot.rollout.strategies.piper_metrics import METRICS, _plot, summarize
from lerobot.rollout.strategies.piper_shadow import PiperShadowStrategy, validate_shadow
from lerobot.scripts.piper_monitor import _link
from lerobot.scripts.piper_record import PassiveLog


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
