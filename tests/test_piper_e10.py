"""E10 frame conventions, guarded IK and diagnostics with no robot or camera."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from lerobot.common.piper import (
    ACTION_EE,
    ACTION_JOINT,
    ACTION_NAMES,
    JOINTS,
    STATE_NAMES,
)
from lerobot.processor.piper_geometry.calibration import pose9
from lerobot.robots.piper import PiperFollowerConfig
from lerobot.robots.piper.robot_kinematic_processor import (
    URDF,
    PiperIKError,
    PiperInverseKinematics,
    make_piper_ik_processor,
    tcp_transform,
)
from lerobot.rollout.strategies.piper_metrics import ShadowLog
from lerobot.rollout.strategies.piper_shadow import (
    PiperShadowStrategy,
    decode_prediction,
)


def test_e10_decoder_leaves_queue_in_tcp_space():
    chunk = torch.arange(160).reshape(1, 16, 10).float()
    actions, xyz = decode_prediction(chunk[0, 3], chunk, None, 3, ACTION_EE)
    np.testing.assert_array_equal(actions, chunk[0])
    np.testing.assert_array_equal(xyz, chunk[0, :, :3])
    with pytest.raises(ValueError, match="shape"):
        decode_prediction(chunk[0, 3], chunk, None, 3, ACTION_JOINT)
    with pytest.raises(ValueError, match="shape"):
        decode_prediction(chunk[0, 4], chunk, None, 3, ACTION_EE)
    chunk[0, 7, 9] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        decode_prediction(chunk[0, 3], chunk, None, 3, ACTION_EE)


def test_rot6d_uses_two_columns_and_rejects_degenerate_predictions():
    a = np.array([0.2, 0.3, 0.4, 0, 2, 0, -3, 0.4, 0, 0.01])
    frame = tcp_transform(a)
    np.testing.assert_allclose(frame[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(frame[:3, 3], a[:3])
    for column in ([0, 0, 0], [0, 2, 1e-7], [np.inf, 0, 0]):
        a[6:9] = column
        with pytest.raises(PiperIKError):
            tcp_transform(a)


@pytest.mark.parametrize("value", [True, 0, 10.5, 101])
def test_reject_unsupported_e10_speed(value):
    with pytest.raises(ValueError, match="ee_speed_percent"):
        PiperFollowerConfig(ee_speed_percent=value)


def test_missing_placo_never_falls_back_to_j7(monkeypatch):
    import lerobot.model

    monkeypatch.setattr(
        lerobot.model, "RobotKinematics", Mock(side_effect=ImportError("missing"))
    )
    with pytest.raises(ImportError, match="E10 requires Placo"):
        make_piper_ik_processor(SimpleNamespace(tool=np.eye(4)))


@pytest.fixture
def tool():
    # A non-axial, rotated tool makes a double offset or a reversed transform visible.
    return np.array(
        [[0, -1, 0, 0.01], [0.8, 0, -0.6, -0.02], [0.6, 0, 0.8, 0.1425], [0, 0, 0, 1]]
    )


@pytest.fixture
def pipeline(tool):
    pytest.importorskip("placo")
    pytest.importorskip("piper_sdk")
    return make_piper_ik_processor(SimpleNamespace(tool=tool))


def target(ik, degrees, width=0.012):
    tcp = ik.kinematics.forward_kinematics(np.asarray(degrees))
    return dict(zip(ACTION_NAMES[ACTION_EE], [*pose9(tcp), width], strict=True))


def measured(degrees):
    return dict(zip(JOINTS, np.deg2rad(degrees), strict=True))


def test_tcp_frame_matches_original_flange_and_workspace(pipeline, tool):
    from lerobot.model import RobotKinematics

    kin = pipeline.get_step(PiperInverseKinematics).kinematics
    flange = RobotKinematics(str(URDF), target_frame_name="link6")
    assert kin.target_frame_name == "gripper_tcp"
    assert kin.joint_names == flange.joint_names
    for angles in (np.zeros(6), np.array([-22, 63, -38, 10, 40, -12])):
        expected = flange.forward_kinematics(angles) @ tool
        np.testing.assert_allclose(kin.forward_kinematics(angles), expected, atol=1e-10)


@pytest.fixture
def nominal_pipeline():
    pytest.importorskip("placo")
    pytest.importorskip("piper_sdk")
    tool = np.eye(4)
    tool[2, 3] = 0.1425
    return make_piper_ik_processor(SimpleNamespace(tool=tool))


def test_tcp_ik_handles_recorded_target_near_joint_two_limit(nominal_pipeline):
    pipeline = nominal_pipeline
    # At J2's lower bound, optimizing link6 gave 3.619 mm error at the fingertips.
    candidate = [
        0.19086617,
        -0.00079186,
        0.19370776,
        -0.10172981,
        -0.05378913,
        -0.97642124,
        -0.01053301,
        0.99688005,
        -0.04686413,
        0.00075027,
    ]
    obs = measured([0.050, 0, -0.7088, -3.865, 12.539, 0])
    result = pipeline((dict(zip(ACTION_NAMES[ACTION_EE], candidate, strict=True)), obs))
    ik = pipeline.get_step(PiperInverseKinematics)
    assert result["q2"] >= 0
    assert ik.last["ik_mm"] == pytest.approx(2.466, abs=0.01)
    assert ik.last["ik_deg"] == pytest.approx(1.218, abs=0.01)


def test_recorded_j6_jump_is_resolved_by_coordinated_ik(nominal_pipeline):
    # Episode 18: unconstrained IK moved J6 by 22.213 deg and put J4 at -12.265 deg.
    candidate = [
        0.21324964,
        0.01643401,
        0.30475622,
        -0.29998434,
        0.37843174,
        -0.86430597,
        0.00726347,
        0.91311795,
        0.39896792,
        -0.00076629,
    ]
    obs = measured([0.81862832, 21.356, -34.555, 3.1382286, 34.904, 14.0054412])
    cmd = dict(zip(ACTION_NAMES[ACTION_EE], candidate, strict=True))
    result = nominal_pipeline((cmd, obs))
    ik = nominal_pipeline.get_step(PiperInverseKinematics)
    assert np.all(np.abs([result[k] - obs[k] for k in JOINTS]) <= ik.max_delta)
    assert np.rad2deg(result["q6"]) == pytest.approx(31.194, abs=0.0001)
    assert np.rad2deg(result["q4"]) == pytest.approx(-7.264, abs=0.01)
    assert ik.last["ik_mm"] < 1.5 and ik.last["ik_deg"] < 2


def test_slot_limits_follow_feedback_and_restore_even_on_error(pipeline, monkeypatch):
    ik = pipeline.get_step(PiperInverseKinematics)
    kin = ik.kinematics

    def limits() -> np.ndarray:
        return np.array([kin.robot.get_joint_limits(name) for name in kin.joint_names])

    def inspect_limits(*, current_joint_pos, desired_ee_pose):
        q = np.deg2rad(current_joint_pos)
        low, high = limits().T
        lower = np.maximum(ik.low, q - ik.max_delta)
        upper = np.minimum(ik.high, q + ik.max_delta)
        assert np.all((low >= lower) & (high <= upper))
        assert np.all(
            (low - lower < np.deg2rad(0.001)) & (upper - high < np.deg2rad(0.001))
        )
        if current_joint_pos[0] < 0:
            raise RuntimeError("simulated solver failure")
        return current_joint_pos

    monkeypatch.setattr(kin, "inverse_kinematics", inspect_limits)
    static = np.column_stack((ik.low, ik.high))
    first = [-140, 4, -165, -96, 66, 116.00044]
    with pytest.raises(PiperIKError, match="simulated solver failure"):
        pipeline((target(ik, first), measured(first)))
    np.testing.assert_array_equal(limits(), static)
    second = [115, 172, -1, 98, -65, -119.00032]
    pipeline((target(ik, second), measured(second)))
    np.testing.assert_array_equal(limits(), static)


def test_empty_slot_is_rejected_before_solve(pipeline, monkeypatch):
    ik = pipeline.get_step(PiperInverseKinematics)
    solve = Mock(side_effect=AssertionError("invalid joint window"))
    monkeypatch.setattr(ik.kinematics, "inverse_kinematics", solve)
    cmd = target(ik, [10, 60, -50, 10, 30, 0])
    with pytest.raises(PiperIKError, match="J6 has no legal target"):
        pipeline((cmd, measured([10, 60, -50, 10, 30, 145])))
    solve.assert_not_called()
    assert "limited_action" not in ik.last


def test_postcheck_rejects_overstep_after_sdk_rounding(pipeline, monkeypatch):
    ik = pipeline.get_step(PiperInverseKinematics)
    q = np.array([10, 60, -50, 10, 30, 17.1887])
    monkeypatch.setattr(ik.kinematics, "inverse_kinematics", lambda **kw: q)
    with pytest.raises(PiperIKError, match="J6 change 17.189 deg exceeds one slot"):
        pipeline((target(ik, q), measured([*q[:5], 0])))
    assert "limited_action" not in ik.last


def test_placo_roundtrip_reseeds_and_preserves_sdk_gripper_limits(pipeline):
    ik = pipeline.get_step(PiperInverseKinematics)
    assert ik.high[0] <= 2.168
    for angle, width, expected in (
        (-30, 0.079, 0.07),
        (50, -0.002, 0),
        (60, 0.015, 0.015),
    ):
        goal = np.array([angle, 60, -50, 10, 30, -12])
        cmd = target(ik, goal, width)
        # Deliberately perturb the cached FK. Each solve must start from feedback.
        ik.kinematics.forward_kinematics(np.zeros(6))
        result = pipeline((cmd, measured(goal - 1)))
        assert tuple(result) == ACTION_NAMES[ACTION_JOINT]
        assert result["gripper_width"] == pytest.approx(expected)
        np.testing.assert_allclose(
            [result[k] for k in JOINTS], np.deg2rad(goal), atol=1e-4
        )
        assert ik.last["ik_mm"] < 0.1 and ik.last["ik_deg"] < 0.1
        assert ik.last["ik_ms"] > 0


@pytest.mark.parametrize(
    "mm, deg",
    [(2.089, 1.878), (10.001, 0), (0, 5.001), (3.084, 5.798), (10.342, 3.874), (15, 8)],
)
def test_finite_tcp_residuals_are_diagnostics_after_quantization(
    pipeline, monkeypatch, mm, deg
):
    ik = pipeline.get_step(PiperInverseKinematics)
    q = np.array([10, 60, -50, 10, 30, 0])
    # Keep the solution fixed to test position and orientation independently.
    monkeypatch.setattr(ik.kinematics, "inverse_kinematics", lambda **kw: q)
    tcp = ik.kinematics.forward_kinematics(q)
    tcp[0, 3] += mm / 1000
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    tcp[:3, :3] = tcp[:3, :3] @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    cmd = dict(zip(ACTION_NAMES[ACTION_EE], [*pose9(tcp), 0.012], strict=True))
    result = pipeline((cmd, measured(q)))
    assert tuple(result) == ACTION_NAMES[ACTION_JOINT]
    np.testing.assert_allclose([result[k] for k in JOINTS], np.deg2rad(q))
    assert list(result.values()) == pytest.approx(ik.last["limited_action"])
    assert ik.last["ik_mm"] == pytest.approx(mm, abs=1e-4)
    assert ik.last["ik_deg"] == pytest.approx(deg, abs=1e-4)


@pytest.mark.parametrize("column, value", [(3, np.nan), (0, np.inf)])
def test_reject_nonfinite_fk_residual(pipeline, monkeypatch, column, value):
    ik = pipeline.get_step(PiperInverseKinematics)
    q = np.array([10, 60, -50, 10, 30, 0])
    cmd = target(ik, q)
    monkeypatch.setattr(ik.kinematics, "inverse_kinematics", lambda **kw: q)
    invalid = np.eye(4)
    invalid[0, column] = value
    monkeypatch.setattr(ik.kinematics, "forward_kinematics", lambda _: invalid)
    with pytest.raises(PiperIKError, match="nonfinite PiPER FK"):
        pipeline((cmd, measured(q)))
    assert "limited_action" not in ik.last


def test_reject_out_of_reach_prediction_before_ik(pipeline, monkeypatch):
    ik = pipeline.get_step(PiperInverseKinematics)
    q = [10, 60, -50, 10, 30, 0]
    solve = Mock(side_effect=AssertionError("out-of-reach target reached solver"))
    monkeypatch.setattr(ik.kinematics, "inverse_kinematics", solve)
    with pytest.raises(PiperIKError, match="beyond PiPER arm and tool reach"):
        pipeline((target(ik, q) | {"tcp_z": 3.0}, measured(q)))
    solve.assert_not_called()
    assert "limited_action" not in ik.last


def test_wrist_target_uses_bounded_solution_and_rejects_invalid_feedback(pipeline):
    ik = pipeline.get_step(PiperInverseKinematics)
    q = [10, 60, -50, 10, 30, 0]
    a, obs = target(ik, q), measured(q)
    for wrist in (40, 60):
        result = pipeline((target(ik, [*q[:5], wrist]), obs))
        assert np.all(np.abs([result[k] - obs[k] for k in JOINTS]) <= ik.max_delta)
    assert ik.last["ik_mm"] > 10 or ik.last["ik_deg"] > 5
    for command, state in (
        (a | {"r00": np.nan}, obs),
        (a, obs | {"q2": np.nan}),
        (a, {}),
    ):
        with pytest.raises(PiperIKError):
            pipeline((command, state))
        assert "limited_action" not in ik.last
    pipeline.reset()
    assert ik.last == {}


def test_out_of_limit_solution_is_rejected_before_sdk_clipping(pipeline, monkeypatch):
    ik = pipeline.get_step(PiperInverseKinematics)
    q = np.array([0, 60, -50, 10, 30, 0])
    monkeypatch.setattr(
        ik.kinematics, "inverse_kinematics", lambda **kw: np.array([130, *q[1:]])
    )
    with pytest.raises(PiperIKError, match="outside"):
        pipeline((target(ik, q), measured(q)))
    assert "limited_action" not in ik.last


def test_shadow_solves_only_selected_row_and_logs_no_physical_target(
    pipeline, tmp_path
):
    strategy = PiperShadowStrategy(SimpleNamespace())
    strategy.ik = pipeline.get_step(PiperInverseKinematics)
    q = [10, 60, -50, 10, 30, 0]
    cmd = target(strategy.ik, q)
    robot = SimpleNamespace(root=tmp_path, overwritten=0)
    cfg = SimpleNamespace(policy=SimpleNamespace(action_key=ACTION_EE))
    ctx = SimpleNamespace(processors=SimpleNamespace(robot_action_processor=pipeline))
    log = ShadowLog(robot, cfg, cuda_graphs=False, compact=True)
    row = {
        "candidate": np.asarray(list(cmd.values())).tolist(),
        "state": [*np.deg2rad(q), *([0.0] * (len(STATE_NAMES) - 6))],
        "status": "valid",
    }
    log.begin(robot)
    strategy._dispatch(ctx, row)
    row.update(strategy.ik.last)
    log.write(row)
    log.finish(robot)
    record = json.loads((tmp_path / "ik.jsonl").read_text())
    assert len(record["candidate"]) == 10 and len(record["limited_action"]) == 7
    assert record["sent_action"] is None
