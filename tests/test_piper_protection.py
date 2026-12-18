"""Offline V3 query and SDK command limits. Never create a CAN socket."""

import io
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
from lerobot.robots.piper import PiperSDKLimits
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


def test_optional_query_reads_controller_settings():
    bus = FakeBus()
    result = read_parameters(bus)
    assert bus.sent == [(0x472, f"0{i}01000000000000") for i in range(1, 7)] + [
        (0x477, "0200000003000000")
    ]
    assert result["joint_deg"] == [[-70.0, 70.0]] * 6
    assert result["speed_rad_s"] == [3.0] * 6
    assert result["collision_levels"] == [3] * 6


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


@pytest.mark.parametrize("width_um", [-1000, 35000, 70980])
def test_limits_match_native_sdk_messages_without_can(width_um):
    # Compare the shadow output with the SDK's actual serialized payloads on a mock transport.
    joints = [40000, 10000, -10000, 2000, 70000, -130000]
    raw = np.array([*np.deg2rad(np.array(joints) / 1000), width_um / 1_000_000])
    original = raw.copy()
    with patch("can.Bus", side_effect=AssertionError):
        limits = PiperSDKLimits()
        result = limits.apply(raw)
        assert limits._sdk._arm_can is None
        with patch.object(limits._sdk, "_arm_can") as transport:
            transport.SendCanMessage.return_value = (
                transport.CAN_STATUS.SEND_MESSAGE_SUCCESS
            )
            limits._sdk.JointCtrl(*joints)
            limits._sdk.GripperCtrl_V3(width_um)
    frames = {
        call.args[0]: bytes(call.args[1])
        for call in transport.SendCanMessage.call_args_list
    }
    encoded = struct.unpack(
        ">6i", b"".join(frames[key] for key in (0x155, 0x156, 0x157))
    )
    np.testing.assert_allclose(np.rad2deg(result[:6]), np.asarray(encoded) / 1000)
    assert result[6] == struct.unpack(">i", frames[0x159][:4])[0] / 1_000_000
    assert np.rad2deg(result[4]) == pytest.approx(69.901)
    assert result[6] == {-1000: 0, 35000: 0.035, 70980: 0.07}[width_um]
    np.testing.assert_array_equal(raw, original)


@pytest.mark.parametrize(
    "raw", ["0007000000000000", "0000000000000001", "0004000000000000"]
)
def test_status_alone_does_not_interrupt_passive_decoding(raw):
    log = f"(1.000000) can0 2A1#{raw}\n"
    assert next(Decoder().read(io.StringIO(log))).reason == "incomplete"


def test_shadow_queue_on_sdk_clipping_expiry_gap_and_receiver_failure():
    robot = SimpleNamespace(
        sdk_limits=PiperSDKLimits(),
        bus=SimpleNamespace(failure=None),
        workspace=SimpleNamespace(target_pose=lambda q: q),
    )
    policy = get_policy_class("flowdp3")(
        FlowDP3Config(num_points=512, down_dims=(16, 32, 64), num_inference_steps=1)
    ).eval()
    chunk = torch.zeros(1, 8, 7)
    chunk[0, 1, 0] = (
        0.4  # Within J1 bounds, even though this exceeds 0.3 rad from feedback.
    )
    chunk[0, 1, 4] = np.deg2rad(75)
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
                state=np.array([0] * 6 + [3.1] + [0] * 16, np.float32),
                vectors=np.zeros((512, 4), np.float32),
            )
            setattr(robot, attr, obs)
        now = slot * period + (period if slot == 3 else 5_000_000)
        if slot == 7:
            robot.bus.failure = RuntimeError("receiver disconnected")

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
        "valid",
        "expired",
        "valid",
        "valid",
    ]
    assert rows[1]["candidate"][6] == pytest.approx(0.08)
    assert rows[1]["limited_action"][0] == pytest.approx(0.4, abs=1e-5)
    assert np.rad2deg(rows[1]["limited_action"][4]) == pytest.approx(69.901)
    assert rows[1]["limited_action"][6] == 0.07
    assert rows[1]["queue_remaining"] == 6
    assert all(not row["dispatch_allowed"] for row in rows)
    assert not policy.count_queued_actions() and policy.last_action_chunk is None


def test_queue_metrics_separate_inference_from_cached_steps(tmp_path):
    rows = []
    for i in range(16):
        rows.append(
            dict.fromkeys(METRICS, 5)
            | {
                "status": "valid",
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
    assert result["on_time_hz"] == 10
    _plot(tmp_path, rows)
