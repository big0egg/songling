"""Offline V3 query, command limits and status interlocks. Never create a CAN socket."""

import io
import json
import struct
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from lerobot.common.piper import ACTION_JOINT, ACTION_NAMES, STATE
from lerobot.inference import SyncInferenceEngine
from lerobot.policies import FlowDP3Config, get_policy_class, make_pre_post_processors
from lerobot.processor.piper_geometry.observation import Observation
from lerobot.robots.piper import PiperProtection
from lerobot.robots.piper.protection import validate_readback
from lerobot.robots.piper.stream import Decoder
from lerobot.rollout.strategies.piper_metrics import METRICS, _plot, summarize
from lerobot.rollout.strategies.piper_shadow import PiperShadowStrategy
from lerobot.scripts.piper_read_protection import read_parameters

can = pytest.importorskip("can")
pytest.importorskip("piper_sdk")


def frame(key, data):
    return can.Message(
        timestamp=time.time(), arbitration_id=key, is_extended_id=False, data=data
    )


class FakeBus:
    def __init__(self):
        self.sent = []
        self.incoming = [frame(i, bytes(8)) for i in range(0x2A1, 0x2A9)]

    def recv(self, timeout):
        return self.incoming.pop(0) if self.incoming else None

    def send(self, msg, timeout):
        self.sent.append((msg.arbitration_id, msg.data.hex()))
        if msg.arbitration_id == 0x472:
            self.incoming.append(
                frame(0x473, struct.pack(">BhhHx", msg.data[0], 700, -700, 300))
            )
        else:
            self.incoming.append(frame(0x47B, bytes([3] * 6 + [0, 0])))


def snapshot():
    bus = FakeBus()
    result = read_parameters(bus)
    assert bus.sent == [(0x472, f"0{i}01000000000000") for i in range(1, 7)] + [
        (0x477, "0200000003000000")
    ]
    return result | {"tx_queries": 7, "interface": "can0"}


def test_protection_query_stops_without_idle_feedback():
    bus = FakeBus()
    bus.incoming[0] = frame(0x2A1, bytes.fromhex("0100000000000000"))
    with pytest.raises(RuntimeError, match="standby"):
        read_parameters(bus)
    assert not bus.sent
    bus.incoming.clear()
    with pytest.raises(RuntimeError, match="missing"):
        read_parameters(bus)
    assert not bus.sent


def test_disabled_or_mismatched_controller_limits_fail_closed():
    data = snapshot()
    validate_readback(data, "can0")
    with pytest.raises(ValueError):
        validate_readback(data, "can1")
    data["speed_rad_s"][0] = 4
    with pytest.raises(ValueError, match="disagree"):
        validate_readback(data, "can0")
    data = snapshot()
    data["replies_hex"][-1] = "0303000303030000"
    with pytest.raises(ValueError, match="collision"):
        validate_readback(data, "can0")
    data = snapshot()
    data["replies_hex"][0] = "0102bcfd44000000"
    with pytest.raises(ValueError, match="speed"):
        validate_readback(data, "can0")


def test_limits_use_v3_without_opening_can(tmp_path):
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(snapshot()))
    with patch("can.Bus", side_effect=AssertionError):
        limits = PiperProtection(path, "can0")
    state = np.zeros(23)
    action = np.zeros(7)
    assert limits.check(action, state, 0.1)["limits_ok"]
    action[4] = np.deg2rad(70)
    action[6] = 0.07098
    result = limits.check(action, state, 0.1)
    assert result["limit_reasons"] == ["j5_position", "gripper_width", "j5_speed"]
    assert np.rad2deg(result["limited_action"][4]) == pytest.approx(69.901)
    assert result["limited_action"][6] == 0.07 and action[6] == 0.07098
    action[4] = 0
    action[6] = -0.001
    assert limits.check(action, state, 0.1)["limited_action"][6] == 0
    action[6] = 0
    action[0] = 0.4
    assert limits.check(action, state, 0.1)["limit_reasons"] == ["j1_speed"]
    state[6] = -3.01
    assert "j1_feedback_speed" in limits.check(action, state, 0.1)["limit_reasons"]
    action[0] = np.nan
    with pytest.raises(ValueError):
        limits.check(action, state, 0.1)


@pytest.mark.parametrize(
    "raw", ["0007000000000000", "0000000000000001", "0004000000000000"]
)
def test_status_stops_shadow_before_next_complete_group(raw):
    log = f"(1.000000) can0 2A1#{raw}\n"
    with pytest.raises(RuntimeError, match="P02"):
        list(Decoder(stop_on_fault=True).read(io.StringIO(log)))
    assert next(Decoder().read(io.StringIO(log))).reason == "incomplete"


def test_shadow_queue_on_limit_expiry_gap_and_feedback_fault(tmp_path):
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(snapshot()))
    robot = SimpleNamespace(
        protection=PiperProtection(path, "can0"),
        bus=SimpleNamespace(failure=None),
        workspace=SimpleNamespace(target_pose=lambda q: q),
    )
    policy = get_policy_class("flowdp3")(
        FlowDP3Config(num_points=512, down_dims=(16, 32, 64), num_inference_steps=1)
    ).eval()
    chunk = torch.zeros(1, 8, 7)
    chunk[0, 1, 6] = 0.08
    policy.predict_action_chunk = Mock(return_value=chunk)

    stats = {
        key: {"mean": torch.zeros(n), "std": torch.ones(n)}
        for key, n in ((STATE, 23), ("action", 7))
    }
    pre, post = make_pre_post_processors(policy_cfg=policy.config, dataset_stats=stats)
    engine = SyncInferenceEngine(
        policy,
        pre,
        post,
        {},
        list(ACTION_NAMES[ACTION_JOINT]),
        "pick_place",
        "cpu",
        "piper_observer",
    )
    engine.reset()
    strategy = PiperShadowStrategy(SimpleNamespace(use_cudnn=False))
    strategy._engine = engine
    strategy.preview = None
    strategy.log = Mock()
    strategy.events = (Mock(), Mock())
    strategy.events[0].elapsed_time.return_value = 1.0
    slots = iter((1, 2, 3, 4, 6, 7))
    period = 100_000_000
    now = 0

    def observe():
        nonlocal now
        slot = next(slots)
        for attr, i in (("previous", slot - 1), ("sample", slot)):
            t = i * period
            obs = Observation(
                {"planned_ns": t, "depth_ns": t, "observation_ready_ns": t},
                state=np.zeros(23, np.float32),
                vectors=np.zeros((512, 4), np.float32),
            )
            setattr(robot, attr, obs)
        now = slot * period + (period if slot == 3 else 5_000_000)
        if slot == 7:
            robot.bus.failure = RuntimeError("collision")

    ctx = SimpleNamespace(
        hardware=SimpleNamespace(
            robot_wrapper=SimpleNamespace(inner=robot, get_observation=observe)
        ),
        runtime=SimpleNamespace(
            cfg=SimpleNamespace(duration=0),
            shutdown_event=SimpleNamespace(is_set=lambda: False),
        ),
        policy=SimpleNamespace(policy=policy, postprocessor=post),
    )
    with (
        patch("time.monotonic_ns", side_effect=lambda: now),
        patch("torch.cuda.memory_allocated", return_value=0),
        pytest.raises(RuntimeError, match="feedback fault"),
    ):
        strategy.run(ctx)
    rows = [call.args[0] for call in strategy.log.write.call_args_list]
    assert [r["action_index"] for r in rows] == [0, 1, 2, 0, 0]
    assert [r["status"] for r in rows] == [
        "valid",
        "blocked",
        "expired",
        "valid",
        "valid",
    ]
    assert rows[0]["accepted_action"] == [0] * 7
    assert rows[1]["accepted_action"] is None and rows[2]["accepted_action"] is None
    assert rows[1]["limit_reasons"] == ["gripper_width"]
    assert all(not row["dispatch_allowed"] for row in rows)
    assert not policy.count_queued_actions() and policy.last_action_chunk is None


def test_queue_metrics_separate_inference_from_cached_steps(tmp_path):
    rows = []
    for i in range(16):
        rows.append(
            dict.fromkeys(METRICS, 5)
            | {
                "status": "blocked" if i == 1 else "valid",
                "limit_reasons": ["j2_speed"] if i == 1 else [],
                "action_index": i % 8,
                "network_ms": None if i % 8 else 52,
                "total_ms": 36 if i % 8 else 91,
                "planned_ns": i * 100_000_000,
                "ready_ns": i * 100_000_000 + 92_000_000,
                "state": [0.0] * 23,
                "tcp": [[0.1, 0.2, 0.3]] * 8,
            }
        )
    result = summarize(rows, 0)
    assert result["network_calls"] == 2
    assert result["slot_hz"] == 10 and result["prediction_hz"] == 1.25
    assert result["latency_ms"]["network_ms"]["p50"] == 52
    assert result["refill_total_ms"]["p50"] == 91
    assert result["limit_reasons"] == {"j2_speed": 1}
    _plot(tmp_path, rows)
