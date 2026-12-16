"""Deterministic V0.3 timing, widths, gap repair, fault and workspace tests."""

from dataclasses import replace

import cv2
import numpy as np
import pytest
from lerobot.cameras.realsense.rgbd_snapshot import RGBDSnapshot
from lerobot.cameras.realsense.rgbd_stream import Capture, Sampler
from lerobot.common.piper import build_actions, build_state, correct_width
from lerobot.datasets.piper.synchronizer import (
    PERIOD,
    HoldRule,
    align_actions,
    sample_feedback,
)
from lerobot.robots.piper.passive import _pose
from lerobot.robots.piper.stream import Cycle

from calibration.workspace import pivot

MS = 1_000_000
RULE = HoldRule("synthetic test", 150, 0.1, 0.01, 0.3)
POSE = _pose(np.zeros(6))


def slots(n):
    return [
        {"frame_index": k, "planned_ns": k * PERIOD, "frame_timestamp_ns": k * PERIOD}
        for k in range(n)
    ]


def goal(t, deg=0):
    return Cycle(t * MS, True, np.full(6, np.deg2rad(deg)), -0.001)


def feedback(t):
    return Cycle(
        t * MS, False, np.zeros(6), -0.00014, dq=np.zeros(6), pose=POSE, effort=-0.27
    )


def events(*goals):
    return sorted(
        [*goals, *(feedback(t) for t in range(-5, 405, 5))], key=lambda e: e.ns
    )


@pytest.mark.parametrize(
    "raw,expected",
    [(-0.001, 0), (-0.00014, 0), (0, 0), (0.00001, 0.00001), (0.071, 0.071)],
)
def test_shared_width_tolerance(raw, expected):
    assert correct_width(raw) == expected
    s = build_state(np.zeros(6), np.zeros(6), POSE, raw, -1.043)
    assert s[21] == pytest.approx(expected) and s[22] == pytest.approx(-1.043)
    labels = build_actions(np.zeros(6), raw, lambda q: POSE)
    assert (
        labels["action_ee"][-1] == labels["action_joint"][-1] == pytest.approx(expected)
    )


@pytest.mark.parametrize("invalid", [-0.001001, -0.002, np.nan, np.inf])
def test_width_faults(invalid):
    with pytest.raises(ValueError):
        correct_width(invalid)


def test_sampling_brackets_rotation_wrap_and_tcp():
    a = replace(feedback(0), pose=_pose(np.array([0, 0, 0, 0, 0, 179])))
    b = replace(
        feedback(6),
        pose=_pose(np.array([20, 0, 0, 0, 0, -179])),
        q=np.ones(6),
        raw_width=0.02,
    )
    tool = np.eye(4)
    tool[0, 3] = 0.1
    result = sample_feedback([a, b], 5 * MS, 3 * MS, tool)
    s = result["state"]
    np.testing.assert_allclose(s[12:15], [-0.09, 0, 0], atol=1e-6)
    assert s[0] == 0.5 and s[21] == pytest.approx(0.01) and result["feedback_corrected"]
    assert result["sync_error_ms"] == 3
    for pair, stamp, rgb in [
        ([a], 3, 3),
        ([a, feedback(20)], 3, 3),
        ([a, b], 3, 14),
        ([a, replace(b, reason="bad")], 3, 3),
    ]:
        with pytest.raises(ValueError):
            sample_feedback(pair, rgb * MS, stamp * MS, tool)


def test_latest_can_goal_not_last_label():
    stream = events(goal(0, 10), goal(80, 15), goal(200, 18))
    base = align_actions(slots(3), stream, 10)
    assert (
        base[1]["action_source"] == "unresolved"
        and base[1]["repair_reason"] == "unverified_hold"
    )
    rows = align_actions(slots(3), stream, 10, RULE)
    assert [r["action_source"] for r in rows] == ["observed", "held", "observed"]
    held = rows[1]
    assert (
        not held["action_valid"] and held["trainable"] and held["reason"] == "no_target"
    )
    assert np.isnan(held["action_raw"]).all() and held["action_timestamp_ns"] is None
    assert held["source_timestamp_ns"] == 80 * MS and held["action_age_ms"] == 20
    np.testing.assert_allclose(
        np.rad2deg([r["target_q"][0] for r in rows]), [10, 15, 18]
    )
    assert rows[0]["action_raw"][-1] == -0.001 and held["target_width_m"] == 0
    assert (
        align_actions(slots(1), events(), 10, RULE)[0]["repair_reason"] == "no_history"
    )


@pytest.mark.parametrize(
    "fault",
    [
        "motion",
        "gap",
        "mode",
        "partial",
        "missing_obs",
        "late",
        "width",
        "incomplete_interval",
        "stale",
    ],
)
def test_never_hold_across_failure(fault):
    raw = slots(4)
    stream = events(goal(0), goal(80))
    if fault == "motion":
        stream = [replace(e, dq=np.ones(6)) if e.ns == 120 * MS else e for e in stream]
    elif fault == "gap":
        stream = [e for e in stream if not 120 * MS <= e.ns < 145 * MS]
    elif fault in ("mode", "width", "partial"):
        bad = (
            Cycle(120 * MS, True, reason=fault)
            if fault == "partial"
            else replace(goal(120), reason=fault)
        )
        stream = events(goal(0), goal(80), bad)
    elif fault == "missing_obs":
        raw[0]["observation_valid"] = False
    elif fault == "late":
        stream = events(goal(0), goal(80), goal(120))
    elif fault == "incomplete_interval":
        raw[1]["interval_complete"] = False
    labels = align_actions(raw, stream, 10, RULE)
    assert not labels[3 if fault == "stale" else 1]["trainable"]
    if fault in (
        "late",
        "mode",
        "width",
        "partial",
        "gap",
        "missing_obs",
        "incomplete_interval",
    ):
        assert not labels[2]["trainable"]


def test_timeline_6000_slots_30hz():
    sampler = Sampler()
    selected = []
    for k in range(18_000):
        t = round(k * 1e9 / 30)
        if 30 <= k < 60:
            continue
        snap = RGBDSnapshot(t, t, None, None)
        cap = Capture(snap, {"color_frame": k, "depth_frame": k})
        selected.extend(sampler.push(cap))
        assert sampler.push(cap) == []
    assert len(selected) == 6000 and sum(cap is None for t, cap in selected) == 10
    assert [t for t, cap in selected] == [k * PERIOD for k in range(6000)]
    rows = slots(6000)
    for r, (_, cap) in zip(rows, selected, strict=True):
        r["observation_valid"] = cap is not None
    aligned = align_actions(rows, [goal(i * 100) for i in range(0, 6000, 2)], 100)
    assert len(aligned) == 6000 and sum(r["trainable"] for r in aligned) == 2995
    with pytest.raises(ValueError, match="regressing"):
        sampler.push(Capture(snap, {"color_frame": 1, "depth_frame": 1}))


def test_pivot_recovers_offset():
    tip = np.array([0.002, 0, 0.11])
    fixed = np.array([0.4, -0.15, 0.01])
    poses = []
    for v in np.random.default_rng(8).normal(size=(8, 3)):
        m = np.eye(4)
        m[:3, :3] = cv2.Rodrigues(v)[0]
        m[:3, 3] = fixed - m[:3, :3] @ tip
        poses.append(m)
    result, _ = pivot(poses)
    np.testing.assert_allclose(result[:3, 3], tip, atol=1e-10)
    with pytest.raises(ValueError):
        pivot([poses[0]] * 6)
