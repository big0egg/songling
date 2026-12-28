"""PiPER interaction, cancellation and homing. No real CAN or camera is opened."""

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from lerobot.inference import PiperRTCInferenceEngine
from lerobot.robots.piper import (
    MotionCancelledError,
    MotionLockedError,
    PiperFollower,
    PiperFollowerConfig,
)
from lerobot.robots.piper.stream import Cycle
from lerobot.rollout import InteractiveSession, LinkedEvent
from lerobot.rollout.configs import PiperStrategyConfig
from lerobot.rollout.strategies.piper import PiperStrategy
from lerobot.rollout.strategies.piper_preview import ShadowPreview
from lerobot.rollout.strategies.piper_session import Phase
from test_piper_follower import attach, target


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def denied(*args, **kwargs):
        pytest.fail("unexpected hardware")

    monkeypatch.setattr("can.Bus", denied)
    monkeypatch.setattr(PiperFollower, "connect", denied)


def robot_at_home(*, home_on_start: bool = False) -> PiperFollower:
    robot = PiperFollower(
        PiperFollowerConfig(
            single_arm=True,
            allow_motion=True,
            gripper_effort=500,
            home_on_start=home_on_start,
            home_joint_deg=[0.0] * 6,
            home_gripper_width_mm=12,
            home_speed_percent=7,
        )
    )
    attach(robot)
    robot.prepare_interaction()
    robot.bus.snapshot = lambda: [
        Cycle(time.monotonic_ns(), False, np.zeros(6), 0.012, dq=np.zeros(6))
    ]
    return robot


@pytest.mark.parametrize(
    "cfg",
    [
        {"home_joint_deg": [1] * 6},
        {"home_gripper_width_mm": 0},
        {"home_joint_deg": [0] * 5, "home_gripper_width_mm": 20},
        {"home_joint_deg": [np.nan] * 6, "home_gripper_width_mm": 10},
        {"home_speed_percent": 0},
        {"home_on_start": True},
        {"home_on_start": "false"},
    ],
)
def test_home_configuration(cfg):
    with pytest.raises(ValueError):
        PiperFollowerConfig(**cfg)


def test_no_home_for_clipped_or_missing_target():
    robot = robot_at_home()
    for goal in ([0, -2, 0, 0, 0, 0], None):
        robot.config.home_joint_deg = goal
        with pytest.raises(ValueError):
            robot.home(lambda: False)
    assert not robot.bus.packets


def test_sdk_joint_then_gripper_and_interrupt_before_gripper():
    robot = robot_at_home()
    robot.home(lambda: False)
    keys = [k for k, _ in robot.bus.packets]
    assert keys == [0x151, 0x155, 0x156, 0x157, 0x159]
    assert robot.bus.packets[0][1][2] == 7
    assert int.from_bytes(robot.bus.packets[-1][1][:4], "big") == 12000
    assert not robot._active and not robot._motion_pending
    robot.bus.packets.clear()
    cancel = threading.Event()
    send = robot.bus.send

    def interrupt(key, data):
        send(key, data)
        if key == 0x157:
            cancel.set()

    robot.bus.send = interrupt
    with pytest.raises(MotionCancelledError):
        robot.home(cancel.is_set)
    robot.request_pause()
    robot.request_pause()
    robot.confirm_pause()
    assert [k for k, _ in robot.bus.packets] == [
        0x151,
        0x155,
        0x156,
        0x157,
        0x150,
        0x150,
    ]
    assert [data[:2] for _, data in robot.bus.packets[-2:]] == [
        bytes([0, 1]),
        bytes([0, 6]),
    ]
    assert not robot._failed


def test_partial_group_cancel_never_replayed():
    robot = robot_at_home()
    cancelled = threading.Event()
    send = robot.bus.send

    def interrupt(key, data):
        send(key, data)
        if key == 0x155:
            cancelled.set()

    robot.bus.send = interrupt
    with pytest.raises(RuntimeError, match="partial"), robot.control(cancelled.is_set):
        robot.send_action(target())
    assert robot._failed and "sent_action" not in robot.sample.metrics
    robot.request_pause()
    assert [k for k, _ in robot.bus.packets] == [0x151, 0x155, 0x150, 0x150]
    with pytest.raises(PermissionError), robot.control(lambda: False):
        pytest.fail("partially sent group must latch failure")


def test_motion_bit_or_unstable_feedback_cannot_confirm_stop():
    robot = robot_at_home()
    robot.bus.status = lambda: (bytes.fromhex("0100010001000000"), True)
    with pytest.raises(MotionLockedError, match="unconfirmed"):
        robot._wait_still(timeout=0.24)
    robot = robot_at_home()
    robot.bus.status = lambda: (bytes.fromhex("0100010000000000"), True)
    robot.bus.snapshot = lambda: [
        Cycle(time.monotonic_ns(), False, np.zeros(6), 0.012, dq=np.ones(6))
    ]
    with pytest.raises(MotionLockedError, match="unconfirmed"):
        robot._wait_still(timeout=0.24)


def new_session(preview=None, *, home_on_start: bool = False):
    robot = robot_at_home(home_on_start=home_on_start)
    strategy = PiperStrategy(PiperStrategyConfig(save_episode=False))
    strategy.log = Mock()
    strategy.preview = preview
    engine = Mock(failed=False, task="pick_place")
    strategy._engine = engine
    wrapper = SimpleNamespace(inner=robot)
    if home_on_start:

        def observe() -> None:
            now = time.monotonic_ns()
            robot.sample.metrics.update(planned_ns=now, depth_ns=now)
            robot.sample.vectors = np.zeros((2048, 4), np.float32)

        wrapper.get_observation = Mock(side_effect=observe)
    ctx = SimpleNamespace(
        runtime=SimpleNamespace(
            cfg=SimpleNamespace(autosteer_interval_s=0, play_sounds=False),
            shutdown_event=LinkedEvent(threading.Event()),
            cadence_report=None,
        ),
        hardware=SimpleNamespace(robot_wrapper=wrapper),
        policy=SimpleNamespace(inference=engine),
    )
    strategy.on_idle = Mock(side_effect=lambda ctx: time.sleep(0.005))
    strategy.run = Mock(side_effect=lambda ctx: ctx.runtime.shutdown_event.wait(5))
    session = InteractiveSession(strategy, ctx)
    session._print = Mock()
    return session, strategy, robot


def wait_for(test, seconds=4):
    deadline = time.monotonic() + seconds
    while not test():
        assert time.monotonic() < deadline
        time.sleep(0.003)


def motion_events(root) -> list[dict]:
    return [
        json.loads(line) for line in (root / "motion.jsonl").read_text().splitlines()
    ]


def test_startup_requires_authorization_and_cannot_be_bypassed() -> None:
    robot = robot_at_home(home_on_start=True)
    robot.config.allow_motion = False
    with pytest.raises(PermissionError):
        robot.prepare_interaction()
    robot.config.allow_motion = True
    robot.config.home_joint_deg[1] = -2
    with pytest.raises(ValueError, match="clipped"):
        robot.prepare_interaction()
    robot.config.home_joint_deg[1] = 0
    robot.prepare_interaction()
    with (
        pytest.raises(PermissionError, match="startup home"),
        robot.control(lambda: False),
    ):
        pytest.fail("policy must not control the arm before startup home")
    assert not robot.bus.packets


def test_startup_moves_once_then_waits_for_a_new_space() -> None:
    session, strategy, robot = new_session(home_on_start=True)
    ctrl = session.controller
    assert "BEFORE /start" in session._render_banner()
    assert ctrl.phase == Phase.STARTUP and not robot.bus.packets
    assert not ctrl.start() and not ctrl.reset() and not ctrl.command("resume")

    # Standby and disabled. Start away from home and only follow a submitted target.
    def status(*, since: int = 0) -> tuple[bytes, bool]:
        ids = dict(robot.bus.packets)
        mode = "0100010000000000" if 0x151 in ids else "0000010000000000"
        return bytes.fromhex(mode), 0x471 in ids

    def feedback() -> list[Cycle]:
        ids = dict(robot.bus.packets)
        q = np.zeros(6) if 0x157 in ids else np.deg2rad([2, 1, -2, 0, 10, 3])
        width = 0.012 if 0x159 in ids else 0.020
        return [Cycle(time.monotonic_ns(), False, q, width, dq=np.zeros(6))]

    robot.bus.status = status
    robot.bus.snapshot = feedback
    worker = threading.Thread(target=ctrl.serve, daemon=True)
    worker.start()
    try:
        wait_for(lambda: 0x157 in dict(robot.bus.packets))
        assert not ctrl.command("space") and not ctrl.episode
        wait_for(lambda: 0x159 in dict(robot.bus.packets))
        assert not ctrl.command("space") and not ctrl.reset()
        wait_for(lambda: ctrl.phase == Phase.READY)
        assert [k for k, _ in robot.bus.packets] == [
            0x471,
            0x151,
            0x155,
            0x156,
            0x157,
            0x159,
        ]
        assert not ctrl.episode and not ctrl.results
        strategy.run.assert_not_called()
        assert ctrl.reset()
        wait_for(lambda: ctrl.phase == Phase.READY)
        assert robot.bus.packets[6:] == robot.bus.packets[1:6]
        assert ctrl.command("space")
        wait_for(lambda: strategy.run.call_count == 1)
    finally:
        ctrl.stop()
        worker.join(3)
    assert not worker.is_alive() and not ctrl.failed


@pytest.mark.parametrize(
    "joint_delta,width,reason",
    [(1.1, 0.012, "J4"), (0.0, 0.014, "Gripper")],
)
def test_drift_after_home_requires_r_before_another_space(
    joint_delta: float, width: float, reason: str
) -> None:
    session, strategy, robot = new_session(home_on_start=True)
    ctrl = session.controller
    ctrl._prepare_startup()
    ctrl._step(Phase.STARTUP)
    assert ctrl.phase == Phase.READY
    packets = list(robot.bus.packets)
    snapshot = robot.bus.snapshot
    robot.bus.snapshot = lambda: [
        Cycle(
            time.monotonic_ns(),
            False,
            np.deg2rad([0, 0, 0, joint_delta, 0, 0]),
            width,
            dq=np.zeros(6),
        )
    ]
    ctrl._step(Phase.READY)
    assert ctrl.phase == Phase.HOME_REQUIRED and reason in ctrl.message
    robot.bus.snapshot = snapshot
    assert not ctrl.command("space") and not ctrl.command("resume")
    strategy.run.assert_not_called()
    assert not ctrl.episode and not ctrl.results and robot.bus.packets == packets
    assert ctrl.reset()
    ctrl._step(Phase.HOMING)
    assert ctrl.phase == Phase.READY and ctrl.command("space")
    assert robot.bus.packets == packets * 2


@pytest.mark.parametrize("pause_during_preflight", [False, True])
def test_drift_between_space_and_fresh_observation_blocks_control(
    pause_during_preflight: bool,
) -> None:
    session, strategy, robot = new_session(home_on_start=True)
    ctrl = session.controller
    ctrl._prepare_startup()
    ctrl._step(Phase.STARTUP)
    packets = list(robot.bus.packets)
    assert ctrl.command("space")

    strategy._engine = Mock(spec=PiperRTCInferenceEngine, failed=False)
    strategy.run.side_effect = lambda ctx: PiperStrategy.run(strategy, ctx)
    strategy._run_policy = Mock()
    observe = strategy.wait_for_observation
    if pause_during_preflight:
        with patch.object(
            strategy,
            "wait_for_observation",
            side_effect=lambda ctx: ctrl.command("pause"),
        ):
            ctrl._step(Phase.RUNNING)
        assert ctrl.phase == Phase.PAUSING
        ctrl._step(Phase.PAUSING)
        assert ctrl.phase == Phase.PAUSED and ctrl.command("resume")

    def preflight(ctx) -> None:
        observe(ctx)
        robot.bus.snapshot = lambda: [
            Cycle(time.monotonic_ns(), False, np.zeros(6), 0.015, dq=np.zeros(6))
        ]

    with patch.object(strategy, "wait_for_observation", side_effect=preflight):
        ctrl._step(Phase.RUNNING)
    strategy._run_policy.assert_not_called()
    assert ctrl.phase == Phase.HOME_REQUIRED and not ctrl.episode
    assert ctrl.results["aborted"] == 1
    assert robot.bus.packets == packets
    assert strategy.before_control is None


def test_resume_away_from_home_does_not_request_home() -> None:
    session, strategy, robot = new_session(home_on_start=True)
    ctrl = session.controller
    ctrl.phase = Phase.PAUSED
    ctrl.episode = True
    robot.home_readiness = Mock(side_effect=AssertionError("resume is not a new trial"))
    strategy.run.side_effect = lambda ctx: ctrl.command("pause")
    assert ctrl.command("resume")
    ctrl._step(Phase.RUNNING)
    assert ctrl.phase == Phase.PAUSING and not robot.bus.packets
    strategy.run.assert_called_once()
    robot.home_readiness.assert_not_called()


@pytest.mark.parametrize("already_pressed_space", [False, True])
def test_speed_spike_does_not_latch_home_or_replay_space(
    already_pressed_space: bool,
) -> None:
    session, strategy, robot = new_session(home_on_start=True)
    ctrl = session.controller
    ctrl._prepare_startup()
    ctrl._step(Phase.STARTUP)
    packets = list(robot.bus.packets)
    samples = [Cycle(0, False, np.zeros(6), 0.012, dq=np.array([0, 0, 0, 0, 0, 0.13]))]
    robot.bus.snapshot = lambda: samples
    if already_pressed_space:
        assert ctrl.command("space")
    ctrl._step(ctrl.phase)
    assert ctrl.phase == Phase.HOME_SETTLING and not ctrl.episode
    for command in ("space", "start", "resume", "toggle", "reset"):
        assert not ctrl.command(command)
    for i in range(1, 41):
        samples.append(Cycle(i * 5_000_000, False, np.zeros(6), 0.012, dq=np.zeros(6)))
    ctrl._step(Phase.HOME_SETTLING)
    assert ctrl.phase == Phase.HOME_SETTLING
    samples.append(Cycle(205_000_000, False, np.zeros(6), 0.012, dq=np.zeros(6)))
    ctrl._step(Phase.HOME_SETTLING)
    assert ctrl.phase == Phase.READY and ctrl._segment_stop.is_set()
    assert robot.bus.packets == packets and not ctrl.episode
    strategy.run.assert_not_called()
    assert ctrl.command("space") and ctrl.phase == Phase.RUNNING


def test_drift_and_controller_fault_still_block_while_settling() -> None:
    session, _, robot = new_session(home_on_start=True)
    ctrl = session.controller
    ctrl._prepare_startup()
    ctrl._step(Phase.STARTUP)
    ctrl.phase = Phase.HOME_SETTLING
    robot.bus.snapshot = lambda: [
        Cycle(time.monotonic_ns(), False, np.zeros(6), 0.014, dq=np.ones(6))
    ]
    ctrl._step(Phase.HOME_SETTLING)
    assert ctrl.phase == Phase.HOME_REQUIRED and "Gripper" in ctrl.message
    assert not ctrl.command("space")
    robot.bus.status = lambda: (bytes.fromhex("0100010001000000"), False)
    with pytest.raises(MotionLockedError, match="lost P02 enable"):
        robot.home_readiness(settling=True)


def test_probe_and_session_need_a_full_fresh_stationary_window() -> None:
    stationary_window = PiperFollower.stationary_window

    stamps = [i * 5_000_000 for i in range(43)]
    samples = [Cycle(ns, False, np.zeros(6), 0.005, dq=np.zeros(6)) for ns in stamps]
    samples[1].dq[5] = 0.13
    pose, reason = stationary_window(samples[:-1], 0)
    assert pose is None and "J6 speed" in reason
    pose, reason = stationary_window(samples, stamps[2])
    assert not reason and np.array_equal(pose, np.zeros(6))
    assert stationary_window(samples, stamps[3])[0] is None
    assert "intervals" in stationary_window(samples[:10] + samples[20:], 0)[1]
    samples[-1].q[3] = np.deg2rad(0.201)
    assert "J4 span" in stationary_window(samples, 0)[1]


def test_stationary_limits_include_exact_boundaries_and_report_excess():
    samples = [
        Cycle(
            i * 5_000_000,
            False,
            np.deg2rad([0, 110, 0, 0, 0, 0]),
            0.005,
            dq=np.zeros(6),
        )
        for i in range(41)
    ]
    samples[10].dq[2] = -0.100
    samples[20].q[1] = np.deg2rad(110.200)
    assert PiperFollower.stationary_window(samples)[0] is not None
    samples[10].dq[2] = -0.101
    assert (
        PiperFollower.stationary_window(samples)[1]
        == "J3 speed 0.101 rad/s exceeds 0.100"
    )
    samples[10].dq[2] = -0.037
    samples[20].q[1] = np.deg2rad(110.201)
    assert (
        PiperFollower.stationary_window(samples)[1] == "J2 span 0.201 deg exceeds 0.200"
    )


@pytest.mark.parametrize("phase", ["end", "pause", "home"])
@pytest.mark.parametrize(
    "speed, span, passes",
    [(-0.100, 0.200, True), (0.101, 0.0, False), (0.0, 0.201, False)],
)
def test_still_limits_in_motion_wait(monkeypatch, phase, speed, span, passes):
    robot = robot_at_home()
    now = 1_000_000_000

    def tick(seconds):
        nonlocal now
        now += round(seconds * 1e9)

    def feedback():
        # Start at the midpoint, then visit both extremes during the same window.
        j4 = (0, -span / 2, span / 2)[(now // 5_000_000) % 3]
        return [
            Cycle(
                now, False, np.deg2rad([0, 0, 0, j4, 0, 0]), 0.012, dq=np.full(6, speed)
            )
        ]

    monkeypatch.setattr(
        "lerobot.robots.piper.follower.time",
        SimpleNamespace(monotonic_ns=lambda: now, sleep=tick),
    )
    robot.bus.snapshot = feedback
    if phase == "home":
        robot._cancel = lambda: (
            False
        )  # An active simulated home checks cancellation every poll.
    options = {
        "end": {"finishing_trial": lambda: True, "requested_ns": now},
        "pause": {},
        "home": {"angles": np.zeros(6), "width": 0.012},
    }[phase]
    if passes:
        assert robot._wait_still(timeout=0.25, **options)
        assert now >= 1_200_000_000
    else:
        with pytest.raises(MotionLockedError, match="unconfirmed"):
            robot._wait_still(timeout=0.25, **options)
    assert not robot.bus.packets


@pytest.mark.parametrize("case", ["cancel", "timeout", "not_arrived"])
def test_probe_rejects_home_before_enabling(case: str) -> None:
    from piper_startup_probe import StartupFollower

    robot = StartupFollower(robot_at_home(home_on_start=True).config)
    attach(robot)
    robot.origin = np.zeros(6)
    robot._homing = True
    robot._cancel = (
        Mock(side_effect=[False, True]) if case == "cancel" else lambda: False
    )
    if case == "not_arrived":
        robot.bus.status = lambda: (bytes.fromhex("0100010001000000"), True)
    clock = Mock()
    clock.monotonic_ns.side_effect = [0, 0, 5_000_000, 2_000_000_000]
    error, match = {
        "cancel": (MotionCancelledError, "revoked"),
        "timeout": (MotionLockedError, "timed out"),
        "not_arrived": (MotionLockedError, "arrival not confirmed"),
    }[case]
    with patch("piper_startup_probe.time", clock), pytest.raises(error, match=match):
        robot._stationary_pose()
    assert not robot.bus.packets


def test_startup_probe_uses_verified_frame_and_blocks_model_commands() -> None:
    from piper_startup_probe import StartupFollower, StartupStrategy, frame_12_home

    angles = [-2.12, 0.0, 0.0, 5.638, 15.239, 9.807]
    rows = [{} for _ in range(12)] + [
        {
            "frame_index": 12,
            "trainable": True,
            "action_valid": True,
            "action_source": "observed",
            "target_q": np.deg2rad(angles),
            "target_width_m": 0.024,
            "planned_ns": 1_200_000_000,
        }
    ]
    assert frame_12_home(rows) == angles
    rows[12]["target_q"][3] += 0.01
    with pytest.raises(ValueError, match="unexpected frame 12"):
        frame_12_home(rows)

    robot = StartupFollower(
        PiperFollowerConfig(
            single_arm=True,
            allow_motion=True,
            home_on_start=True,
            home_joint_deg=angles,
            home_gripper_width_mm=5,
            gripper_effort=500,
        )
    )
    attach(robot)
    strategy = StartupStrategy(PiperStrategyConfig())
    row = {"dispatch_allowed": True}
    strategy._dispatch(Mock(), row)
    assert not row["dispatch_allowed"]
    with pytest.raises(PermissionError, match="blocks policy"):
        robot.send_action(target())
    with pytest.raises(PermissionError, match="confirmed homing"):
        robot.configure()
    assert not robot.bus.packets


@pytest.mark.parametrize("command", ["toggle", "blur"])
def test_startup_interruption_requires_manual_home(command: str) -> None:
    session, strategy, robot = new_session(home_on_start=True)
    ctrl = session.controller
    worker = threading.Thread(target=ctrl.serve, daemon=True)
    worker.start()
    try:
        wait_for(lambda: 0x157 in dict(robot.bus.packets))
        assert ctrl.command(command)
        wait_for(lambda: ctrl.phase == Phase.HOME_PAUSED)
        assert ctrl.command("focus")
        assert not ctrl.command("toggle") and not ctrl.start()
        assert [k for k, _ in robot.bus.packets] == [
            0x151,
            0x155,
            0x156,
            0x157,
            0x150,
            0x150,
        ]
        assert ctrl.reset()
        wait_for(lambda: ctrl.phase == Phase.READY)
        assert not ctrl.episode and not ctrl.results
        strategy.run.assert_not_called()
    finally:
        ctrl.stop()
        worker.join(3)
    assert not worker.is_alive() and not ctrl.failed


def test_unfocused_startup_never_moves_on_focus() -> None:
    session, strategy, robot = new_session(Mock(), home_on_start=True)
    ctrl = session.controller
    worker = threading.Thread(target=ctrl.serve, daemon=True)
    worker.start()
    try:
        wait_for(lambda: ctrl.phase == Phase.HOME_PAUSED)
        assert ctrl.command("focus") and not ctrl.command("space")
        assert not ctrl.command("resume") and ctrl.phase == Phase.HOME_PAUSED
    finally:
        ctrl.stop()
        worker.join(3)
    assert not worker.is_alive() and not ctrl.failed and not robot.bus.packets
    strategy.run.assert_not_called()


@pytest.mark.parametrize("event", ["stop", "display_failure"])
def test_first_preview_can_abort_before_startup_motion(event: str) -> None:
    preview = Mock()
    session, strategy, robot = new_session(preview, home_on_start=True)
    ctrl = session.controller

    def first_view(controller) -> None:
        assert controller.command("focus")
        if event == "display_failure":
            raise RuntimeError("display unavailable")
        controller.stop()

    preview.refresh.side_effect = first_view
    ctrl.serve()
    assert ctrl.stopped and ctrl.failed == (event == "display_failure")
    assert not robot.bus.packets and not ctrl.episode
    strategy.run.assert_not_called()


def test_pause_while_waiting_for_first_camera_frame_revokes_startup() -> None:
    session, strategy, robot = new_session(home_on_start=True)
    ctrl = session.controller
    entered = threading.Event()
    release = threading.Event()
    observe = ctrl._ctx.hardware.robot_wrapper.get_observation.side_effect

    def blocked_observation() -> None:
        entered.set()
        assert release.wait(2)
        observe()

    ctrl._ctx.hardware.robot_wrapper.get_observation.side_effect = blocked_observation
    worker = threading.Thread(target=ctrl.serve, daemon=True)
    worker.start()
    try:
        assert entered.wait(2) and ctrl.command("toggle")
        release.set()
        wait_for(lambda: ctrl.phase == Phase.HOME_PAUSED)
        assert not ctrl.start() and not ctrl.command("resume")
    finally:
        release.set()
        ctrl.stop()
        worker.join(3)
    assert not worker.is_alive() and not ctrl.failed and not robot.bus.packets
    strategy.run.assert_not_called()


def test_startup_gripper_timeout_locks_out_policy(tmp_path) -> None:
    session, strategy, robot = new_session(home_on_start=True)
    ctrl = session.controller
    robot.root = tmp_path
    robot.config.home_gripper_width_mm = 5
    wait = robot._wait_still
    robot._wait_still = lambda **kw: wait(**(kw | {"timeout": 0.4}))
    worker = threading.Thread(target=ctrl.serve, daemon=True)
    worker.start()
    try:
        wait_for(lambda: ctrl.phase == Phase.LOCKED)
        assert 0x159 in dict(robot.bus.packets)
        assert not ctrl.start() and not ctrl.reset() and not ctrl.episode
        strategy.run.assert_not_called()
    finally:
        ctrl.stop()
        worker.join(3)
    assert not worker.is_alive() and not ctrl.failed
    rows = motion_events(tmp_path)
    assert [row["event"] for row in rows] == ["home_requested", "locked"]
    assert rows[-1]["phase"] == "startup" and "gripper stage" in rows[-1]["reason"]
    assert rows[-1]["gripper_mm"] == 12 and rows[-1]["home_gripper_mm"] == 5
    assert list(rows[-1]["home_progress_ns"]) == [
        "joints_sent",
        "joints_confirmed",
        "gripper_sent",
    ]


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_pause_focus_resume_end_label_and_home(outcome):
    session, strategy, robot = new_session()
    ctrl = session.controller
    assert set(session._commands) == {
        "start",
        "reset",
        "end",
        "success",
        "failure",
        "stop",
        "pause",
        "resume",
        "help",
    }
    worker = threading.Thread(target=ctrl.serve, daemon=True)
    worker.start()
    try:
        assert ctrl.start()
        wait_for(lambda: strategy.run.call_count == 1)
        assert not ctrl.reset() and not ctrl.start()
        session._piper_key("/blur")
        assert not ctrl.reset()
        wait_for(lambda: ctrl.phase == Phase.PAUSED)
        assert not ctrl.command("resume")
        session._piper_key("/focus")
        assert ctrl.phase == Phase.PAUSED
        assert ctrl.command("toggle")
        wait_for(lambda: strategy.run.call_count == 2)
        assert ctrl.pauses == 1
        session._piper_key("/space")
        wait_for(lambda: ctrl.phase == Phase.REVIEW)
        assert not ctrl.start() and not ctrl.command("toggle")
        session._handle_line("/" + outcome)
        wait_for(lambda: ctrl.phase == Phase.READY)
        assert ctrl.results[outcome] == 1 and not robot.bus.packets
        assert ctrl.reset()
        wait_for(lambda: ctrl.phase == Phase.HOMING)
        assert not ctrl.command("space")
        wait_for(lambda: ctrl.phase == Phase.READY)
        assert strategy.run.call_count == 2 and not ctrl.command("toggle")
        assert [k for k, _ in robot.bus.packets] == [0x151, 0x155, 0x156, 0x157, 0x159]
        assert ctrl.start()
        wait_for(lambda: strategy.run.call_count == 3)
    finally:
        ctrl.stop()
        worker.join(3)
    assert not worker.is_alive() and not ctrl.failed
    assert ctrl.results["aborted"] == 1


@pytest.mark.parametrize("command", ["toggle", "blur", "end", "stop"])
def test_revoked_during_observation_keeps_the_consumed_frame(command):
    from test_piper_recorder import sample

    session, strategy, robot = new_session()
    ctrl = session.controller
    ctx = ctrl._ctx
    ctx.runtime.cfg.duration = 0
    ctx.policy.policy = Mock()
    ctx.policy.policy.config.n_obs_steps = 2
    robot.sample = sample(0, sent=False)
    frame = sample(1, sent=False)
    rec = Mock(active=True, last_ns=robot.sample.metrics["planned_ns"])
    ctrl.recorder = rec
    ctrl.episode = True

    def receive():
        assert ctrl.command(command)
        # The single-slot reader returns one more observation before the loop
        # sees the stop event. No policy tick or action can use this packet.
        robot.sample = frame
        robot.latest = sample(2, sent=False)
        return {}

    ctx.hardware.robot_wrapper.get_observation = receive
    strategy.run.side_effect = strategy._predict
    assert ctrl.start()
    ctrl._run_motion(Phase.RUNNING)
    rec.capture.assert_called_once_with(
        frame, "ending" if command == "end" else "stopping"
    )
    assert not robot.bus.packets
    strategy._engine.get_action.assert_not_called()


@pytest.mark.parametrize("already_saved", [False, True])
def test_pause_never_copies_idle_or_already_recorded_frame(already_saved):
    from test_piper_recorder import sample

    session, strategy, robot = new_session()
    ctrl = session.controller
    robot.sample = sample(0, sent=False)
    ctrl.recorder = Mock(active=True, last_ns=None)

    def run(ctx):
        if already_saved:
            robot.sample = sample(1, sent=False)
            ctrl.recorder.last_ns = robot.sample.metrics["planned_ns"]
        assert ctrl.command("pause")

    strategy.run.side_effect = run
    assert ctrl.start()
    ctrl._run_motion(Phase.RUNNING)
    ctrl.recorder.capture.assert_not_called()


def end_one_target(*, home_on_start=False, during_send=False):
    """Run the live control context with one synthetic policy step and a memory bus."""
    session, strategy, robot = new_session(home_on_start=home_on_start)
    ctrl = session.controller
    if home_on_start:
        ctrl._prepare_startup()
        ctrl._step(Phase.STARTUP)
        assert ctrl.phase == Phase.READY
        robot.bus.packets.clear()

    send = robot.bus.send

    def submit(key, data):
        send(key, data)
        if during_send and key == 0x155:
            assert ctrl.command("space")

    def predict(ctx):
        robot.sample.metrics["deadline_ns"] = time.monotonic_ns() + 100_000_000
        robot.send_action(target())
        if not during_send:
            assert ctrl.command("space")
        assert ctx.runtime.shutdown_event.is_set()
        with pytest.raises(MotionCancelledError):
            robot.send_action(target())

    strategy._predict = predict
    strategy.run.side_effect = strategy._run_policy
    assert ctrl.command("space")
    with (
        patch.object(robot.bus, "send", submit),
        patch.object(
            robot,
            "request_pause",
            side_effect=AssertionError("normal end requested a pause"),
        ),
    ):
        ctrl._step(Phase.RUNNING)
    assert ctrl.phase == Phase.ENDING and robot._motion_pending
    assert [k for k, _ in robot.bus.packets] == [0x151, 0x155, 0x156, 0x157, 0x159]
    strategy._engine.pause.assert_called()
    strategy._engine.reset.assert_called()
    return ctrl, strategy, robot


@pytest.mark.parametrize("outcome", ["success", "failure", "aborted"])
def test_space_finishes_only_the_current_target_then_requires_manual_r(outcome):
    ctrl, strategy, robot = end_one_target(home_on_start=True, during_send=True)
    packets = list(robot.bus.packets)
    for command in ("space", "reset", "resume", "success", "failure"):
        assert not ctrl.command(command)
    status = robot.bus.status
    arrived = time.monotonic_ns() + 50_000_000
    robot.bus.status = lambda: (
        (bytes.fromhex("0100010001000000"), True)
        if time.monotonic_ns() < arrived
        else status()
    )
    ctrl._step(Phase.ENDING)
    assert time.monotonic_ns() >= arrived + 200_000_000
    assert ctrl.phase == Phase.REVIEW and ctrl.pauses == 0
    assert not robot._motion_pending and not robot._pause_ns
    assert not ctrl.command("space") and not ctrl.command("toggle")
    if outcome != "aborted":
        assert ctrl.command(outcome)
        ctrl._step(Phase.SAVING)
        assert ctrl.phase == Phase.HOME_REQUIRED
        assert not ctrl.command("space")
    assert robot.bus.packets == packets
    robot.bus.status = status
    assert ctrl.reset()
    ctrl._step(Phase.HOMING)
    assert ctrl.results == {outcome: 1} and ctrl.phase == Phase.READY
    assert [k for k, _ in robot.bus.packets[5:]] == [0x151, 0x155, 0x156, 0x157, 0x159]
    assert strategy.run.call_count == 1
    assert ctrl.command("space") and ctrl.phase == Phase.RUNNING


@pytest.mark.parametrize("command", ["toggle", "blur", "stop"])
def test_urgent_command_preempts_normal_end(command):
    ctrl, _, robot = end_one_target()
    snapshot = robot.bus.snapshot
    interrupted = threading.Event()

    def feedback():
        if not interrupted.is_set():
            interrupted.set()
            assert ctrl.command(command)
            assert [k for k, _ in robot.bus.packets[5:]] == [0x150, 0x150]
        return snapshot()

    robot.bus.snapshot = feedback
    ctrl._step(Phase.ENDING)
    assert interrupted.is_set() and robot._motion_pending and robot._pause_ns
    assert not ctrl.reset() and not ctrl.command("space")
    if command == "stop":
        assert ctrl.phase == Phase.EXIT
        ctrl._work()
        assert ctrl.stopped and ctrl.results == {"aborted": 1}
    else:
        assert ctrl.phase == Phase.PAUSING
        ctrl._step(Phase.PAUSING)
        assert ctrl.phase == Phase.PAUSED and ctrl.pauses == 1
        assert ctrl.command("space")
        ctrl._step(Phase.ENDING)
        assert ctrl.phase == Phase.REVIEW
    assert not robot._motion_pending
    assert [k for k, _ in robot.bus.packets[5:]] == [0x150, 0x150]


@pytest.mark.parametrize("cause", ["shutdown", "engine_failure"])
def test_normal_end_cannot_override_failure_during_target(cause):
    session, strategy, robot = new_session()
    ctrl = session.controller
    send = robot.bus.send

    def submit(key, data):
        send(key, data)
        if key == 0x155:
            assert ctrl.command("space")
            if cause == "shutdown":
                ctrl._global_shutdown.set()
            else:
                strategy._engine.failed = True

    strategy._predict = lambda ctx: robot.send_action(target())
    strategy.run.side_effect = strategy._run_policy
    assert ctrl.command("space")
    with (
        patch.object(robot.bus, "send", submit),
        patch.object(robot, "request_pause", side_effect=AssertionError),
        pytest.raises(RuntimeError, match="partial P02 target interrupted"),
    ):
        ctrl._step(Phase.RUNNING)
    assert robot._failed and "sent_action" not in robot.sample.metrics
    assert [key for key, _ in robot.bus.packets] == [0x151, 0x155]


def test_ending_observation_recorded_once_without_repeating_action(tmp_path):
    import pyarrow.parquet as pq
    from lerobot.rollout.strategies.piper_recorder import PiperRecorder
    from test_piper_recorder import sample

    rec = PiperRecorder(tmp_path, {"fps": 10}, capacity=2)
    try:
        rec.begin()
        ctrl, _, robot = end_one_target()
        ctrl.recorder = rec
        rec.capture(sample(0), "running")
        robot.latest = sample(1)
        ctrl._step(Phase.ENDING)
        assert ctrl.command("success")
        ctrl._step(Phase.SAVING)
        ctrl.stop()
        ctrl._work()
    finally:
        rec.close()
    rows = pq.read_table(tmp_path / "episode_000001" / "frames.parquet").to_pylist()
    assert [row["phase"] for row in rows] == ["running", "ending"]
    assert rows[0]["action_valid"] and rows[1]["image_valid"]
    assert rows[1]["state"] is not None and not rows[1]["action_valid"]
    assert rows[1]["action"] is None and rows[1]["action_ns"] is None
    assert 0x150 not in dict(robot.bus.packets)


def test_normal_end_timeout_locks_without_queued_home():
    ctrl, strategy, robot = end_one_target()
    robot.bus.status = lambda: (bytes.fromhex("0100010001000000"), True)
    # Include time already spent leaving the policy loop in the two-second budget.
    ctrl._end_requested_ns -= 1_900_000_000
    strategy.on_idle.side_effect = lambda ctx: ctrl.stop()
    ctrl._work()
    assert ctrl.phase == Phase.LOCKED and "normal end" in ctrl.lock_reason
    assert ctrl.results == {"fault": 1}
    assert not ctrl.reset() and not ctrl.command("space")
    assert [k for k, _ in robot.bus.packets[5:]] == [0x150, 0x150]


@pytest.fixture
def review_feedback(monkeypatch):
    """A 200 Hz CAN stream and a separate, slower UI/observation loop."""
    from lerobot.robots.piper.control_bus import ControlBus
    from test_piper_follower import frame

    session, strategy, robot = new_session()
    ctrl = session.controller
    strategy.on_idle = Mock()
    now = 1_000_000_000
    clock = SimpleNamespace(
        monotonic_ns=lambda: now, sleep=lambda sec: feed(round(sec * 1000))
    )
    monkeypatch.setattr("lerobot.robots.piper.follower.time", clock)
    monkeypatch.setattr("lerobot.robots.piper.control_bus.time", clock)
    bus = robot.bus = ControlBus("offline", 0)
    bus.thread = SimpleNamespace(is_alive=lambda: True)
    bus.send = Mock(side_effect=AssertionError("unexpected CAN write"))

    def feed(
        ms, *, status="0100010000000000", enabled=True, speed=0, j6=0, width=0.012
    ):
        nonlocal now
        for _ in range(ms // 5):
            now += 5_000_000
            for key in (0x2A1, *range(0x261, 0x267)):
                data = "00e6001d15400000" if enabled else "00e6001d15000000"
                message = frame(key, status if key == 0x2A1 else data)
                message.timestamp = now / 1e9
                bus._inspect(message)
            q = np.deg2rad([0, 0, 0, 0, 0, j6])
            bus.feedback.append(Cycle(now, False, q, width, dq=np.full(6, speed)))

    feed(250)
    robot._configured_once = True
    ctrl.phase = Phase.ENDING
    ctrl.episode = True
    ctrl._step(Phase.ENDING)
    assert ctrl.phase == Phase.REVIEW
    yield ctrl, feed
    bus.send.assert_not_called()
    strategy.run.assert_not_called()


@pytest.fixture
def post_home(review_feedback, tmp_path):
    """Label the trial, then run both R stages with a simulated controller."""
    ctrl, feed = review_feedback
    robot = ctrl.robot
    robot.root = tmp_path
    robot.config.home_on_start = True
    ctrl.recorder = Mock()
    ctrl.recorder.name = "episode_000020"
    assert ctrl.command("success")
    ctrl._step(Phase.SAVING)
    assert ctrl.reset()
    with patch.object(robot.bus, "check_link"), patch.object(robot.bus, "send") as send:
        ctrl._step(Phase.HOMING)
        assert [call.args[0] for call in send.call_args_list] == [
            0x151,
            0x155,
            0x156,
            0x157,
            0x159,
        ]
    assert ctrl.phase == Phase.READY and not ctrl.episode
    yield ctrl, feed
    assert ctrl.results == {"success": 1}
    ctrl.recorder.end.assert_called_once_with("success", 0, lock_reason="")
    ctrl.recorder.begin.assert_not_called()


@pytest.mark.parametrize("key", [None, "space", "reset"])
def test_arrival_flicker_after_r_needs_fresh_standstill_and_a_new_key(
    post_home, tmp_path, key
) -> None:
    ctrl, feed = post_home
    if key:
        assert ctrl.command(key)
    feed(5, status="0100010001000000")
    if key is None:
        feed(95)  # The entire glitch occurred between two idle ticks.
    ctrl._step(ctrl.phase)
    assert ctrl.phase == Phase.HOME_SETTLING and ctrl._segment_stop.is_set()
    for command in ("space", "reset", "resume", "toggle"):
        assert not ctrl.command(command)
    feed(200)
    feed(5, speed=0.101)
    feed(200)
    ctrl._step(ctrl.phase)
    assert ctrl.phase == Phase.HOME_SETTLING
    feed(5)
    ctrl._step(ctrl.phase)
    assert (
        ctrl.phase == Phase.READY and ctrl._segment_stop.is_set() and not ctrl.episode
    )
    rows = motion_events(tmp_path)
    assert [row["event"] for row in rows] == [
        "home_requested",
        "home_confirmed",
        "home_settling",
        "ready",
    ]
    assert (
        rows[1]["phase"] == "homing"
        and "gripper_confirmed" in rows[1]["home_progress_ns"]
    )
    assert "arrival" in rows[2]["reason"] and rows[-1]["enabled"]
    assert ctrl.command("space") and ctrl.phase == Phase.RUNNING


def test_repeated_arrival_loss_after_r_times_out_without_overwriting_trial(
    post_home, tmp_path
) -> None:
    ctrl, feed = post_home
    feed(5, status="0100010001000000")
    ctrl._step(ctrl.phase)
    for _ in range(24):
        feed(195)
        feed(5, status="0100010001000000")
        ctrl._step(ctrl.phase)
        assert ctrl.phase == Phase.HOME_SETTLING
    feed(200, status="0100010001000000")
    ctrl._strategy.on_idle.reset_mock()
    ctrl._strategy.on_idle.side_effect = lambda ctx: (
        ctrl.stop() if ctrl._strategy.on_idle.call_count == 2 else None
    )
    ctrl._work()
    assert ctrl.phase == Phase.LOCKED and ctrl.robot._failed
    assert not ctrl.reset() and not ctrl.command("space")
    rows = motion_events(tmp_path)
    assert rows[-1]["event"] == "locked" and rows[-1]["phase"] == "home_settling"
    assert rows[-1]["last_episode"] == "episode_000020"
    assert rows[-1]["status_2a1"] == "0100010001000000"
    assert "5 s after home" in rows[-1]["reason"] == ctrl.lock_reason


@pytest.mark.parametrize(
    "loss",
    [
        {"enabled": False},
        {"status": "0000010000000000"},
        {"status": "0100020000000000"},
    ],
)
def test_control_loss_after_home_is_latched_even_between_observations(
    post_home, loss
) -> None:
    ctrl, feed = post_home
    feed(5, status="0100010001000000")
    ctrl._step(ctrl.phase)
    feed(5, **loss)
    feed(250)
    with pytest.raises(
        MotionLockedError, match="lost P02 enable or control mode after home"
    ):
        ctrl._step(ctrl.phase)
    assert ctrl.robot._failed


@pytest.mark.parametrize("drift_during_wait", [False, True])
def test_recovered_arrival_after_home_never_waives_pose_tolerance(
    post_home, drift_during_wait: bool
) -> None:
    ctrl, feed = post_home
    feed(5, status="0100010001000000", j6=1.1 if drift_during_wait else 0)
    ctrl._step(ctrl.phase)
    feed(250, j6=0 if drift_during_wait else 1.1)
    ctrl._step(ctrl.phase)
    assert ctrl.phase == Phase.HOME_REQUIRED and "J6" in ctrl.message
    assert not ctrl.command("space")


def test_manual_home_without_startup_rechecks_arrival_and_allows_quit() -> None:
    session, strategy, robot = new_session(home_on_start=False)
    ctrl = session.controller
    assert ctrl.reset()
    ctrl._step(Phase.HOMING)
    packets = list(robot.bus.packets)
    robot.bus.status = lambda: (bytes.fromhex("0100010001000000"), True)
    ctrl._step(Phase.READY)
    assert ctrl.phase == Phase.HOME_SETTLING and not ctrl.command("space")
    ctrl.stop()
    ctrl._work()
    assert ctrl.stopped and not ctrl.failed and robot.bus.packets == packets
    strategy.run.assert_not_called()


@pytest.mark.parametrize("labelled", [False, True])
def test_post_trial_arrival_recheck_returns_to_same_screen(review_feedback, labelled):
    ctrl, feed = review_feedback
    if labelled:
        ctrl.robot.config.home_on_start = True
        assert ctrl.command("success")
        ctrl._step(Phase.SAVING)
    original = ctrl.phase
    assert original == (Phase.HOME_REQUIRED if labelled else Phase.REVIEW)
    # A five-millisecond loss is over before the next camera slot.
    feed(5, status="0100010001000000")
    feed(95)
    ctrl._step(original)
    assert ctrl.phase == Phase.REVIEW_SETTLING
    assert ctrl._segment_stop.is_set()
    for key in ("space", "start", "resume", "toggle", "reset", "success", "failure"):
        assert not ctrl.command(key)
    feed(195)
    ctrl._step(ctrl.phase)
    assert ctrl.phase == Phase.REVIEW_SETTLING
    feed(5)
    ctrl._step(ctrl.phase)
    assert ctrl.phase == original and not ctrl.message
    assert ctrl._segment_stop.is_set() and ctrl.episode != labelled
    assert ctrl.results == ({"success": 1} if labelled else {})
    assert ctrl.reset() and ctrl.phase == Phase.HOMING


@pytest.mark.parametrize(
    "disturbance", [{"speed": 0.101}, {"j6": 0.201}, {"width": 0.0126}]
)
def test_review_needs_a_fresh_stationary_window_before_r(review_feedback, disturbance):
    ctrl, feed = review_feedback
    assert ctrl.reset()  # The status changes before the worker can start homing.
    feed(10, status="0100010001000000")
    ctrl._step(Phase.HOMING)
    assert ctrl.phase == Phase.REVIEW_SETTLING and ctrl.episode
    feed(250)
    feed(5, **disturbance)
    feed(195)
    ctrl._step(ctrl.phase)
    assert ctrl.phase == Phase.REVIEW_SETTLING and not ctrl.reset()
    feed(10)
    ctrl._step(ctrl.phase)
    assert ctrl.phase == Phase.REVIEW and ctrl.episode and not ctrl.results
    assert ctrl._segment_stop.is_set()


@pytest.mark.parametrize(
    "loss",
    [
        {"enabled": False},
        {"status": "0000010000000000"},
        {"status": "0100020000000000"},
        {"status": "0100010002000000"},
    ],
)
def test_review_control_loss_latches_between_ticks(review_feedback, loss):
    ctrl, feed = review_feedback
    feed(5, status="0100010001000000")
    ctrl._step(Phase.REVIEW)
    feed(5, **loss)
    feed(250)
    with pytest.raises(MotionLockedError, match="during review"):
        ctrl._step(ctrl.phase)
    assert ctrl.robot._failed


def test_review_repeated_arrival_edges_do_not_extend_deadline(review_feedback):
    ctrl, feed = review_feedback
    feed(5, status="0100010001000000")
    ctrl._step(Phase.REVIEW)
    for _ in range(24):
        feed(195)
        feed(5, status="0100010001000000")
        ctrl._step(ctrl.phase)
        assert ctrl.phase == Phase.REVIEW_SETTLING
    feed(200)
    # Exit on the second tick even if a regression leaves the test clock frozen.
    ctrl._strategy.on_idle.reset_mock()
    ctrl._strategy.on_idle.side_effect = lambda ctx: (
        ctrl.stop() if ctrl._strategy.on_idle.call_count == 2 else None
    )
    ctrl._work()
    assert ctrl.phase == Phase.LOCKED and "5 s" in ctrl.lock_reason
    assert ctrl.results == {"fault": 1} and ctrl.robot._failed
    assert not ctrl.reset() and not ctrl.command("resume")


def test_quit_during_review_settling_never_starts_motion(review_feedback):
    ctrl, feed = review_feedback
    feed(5, status="0100010001000000")
    ctrl._step(Phase.REVIEW)
    assert ctrl.phase == Phase.REVIEW_SETTLING
    ctrl.stop()
    ctrl._work()
    assert ctrl.stopped and ctrl.results == {"aborted": 1}


def test_pause_while_observation_blocked_and_r_requires_standstill():
    session, strategy, robot = new_session()
    ctrl = session.controller
    blocked = threading.Event()
    release = threading.Event()

    def run(ctx):
        robot.sample.metrics["deadline_ns"] = time.monotonic_ns() + 100_000_000
        with robot.control(ctx.runtime.shutdown_event.is_set):
            robot.send_action(target())
            blocked.set()
            release.wait(3)

    strategy.run.side_effect = run
    worker = threading.Thread(target=ctrl.serve, daemon=True)
    worker.start()
    try:
        ctrl.start()
        assert blocked.wait(2)
        assert ctrl.command("pause")
        assert [i for i, _ in robot.bus.packets][-2:] == [0x150, 0x150]
        assert (
            ctrl.phase == Phase.PAUSING
            and not ctrl.reset()
            and not ctrl.command("resume")
        )
        release.set()
        wait_for(lambda: ctrl.phase == Phase.PAUSED)
        assert ctrl.reset()
        wait_for(lambda: len(robot.bus.packets) >= 11)
        assert ctrl.command("toggle")
        wait_for(lambda: ctrl.phase == Phase.HOME_PAUSED)
        assert ctrl.results["aborted"] == 1 and not ctrl.command("toggle")
        assert not ctrl.start() and ctrl.reset()
        wait_for(lambda: ctrl.phase == Phase.READY)
        assert strategy.run.call_count == 1
    finally:
        release.set()
        ctrl.stop()
        worker.join(3)
    assert not ctrl.failed


def test_fault_is_terminal():
    session, strategy, robot = new_session()
    strategy.run.side_effect = RuntimeError("CAN fault")
    ctrl = session.controller
    assert ctrl.start()
    ctrl.serve()
    assert ctrl.phase == Phase.FAULT and ctrl.failed and ctrl.results["fault"] == 1
    assert not ctrl.start() and not ctrl.reset() and not ctrl.command("resume")
    assert not robot.bus.packets


def test_window_keys_and_repeat():
    pytest.importorskip("tkinter")
    with (
        patch("tkinter.Tk"),
        patch("tkinter.Label"),
        patch("PIL.ImageTk.PhotoImage"),
        patch("torch.cuda.get_device_name", return_value="mock"),
    ):
        geometry = SimpleNamespace(
            lower=np.zeros(3), upper=np.ones(3), depth_scale=0.001
        )
        preview = ShadowPreview(threading.Event(), geometry, execution=True)
        session, _, _ = new_session(preview)
    ctrl = session.controller
    preview._focus(True)
    key = lambda name: SimpleNamespace(keysym=name, state=0)
    preview._press(key("space"))
    preview._press(key("space"))
    assert ctrl.phase == Phase.RUNNING
    preview._press(key("p"))
    preview._release(key("p"))
    preview._press(key("p"))
    assert ctrl.phase == Phase.PAUSING
    preview._press(key("r"))
    assert ctrl.phase == Phase.PAUSING
    preview._focus(False)
    assert not ctrl.focused
    preview._press(key("Escape"))
    assert ctrl.phase == Phase.EXIT
    preview.close()


@pytest.mark.gpu
@pytest.mark.parametrize("record", [False, True])
def test_cuda_archive_interaction(tmp_path, record):
    import json

    import cv2
    import pyarrow.parquet as pq
    import torch
    from lerobot.processor.piper_geometry.observation import Observation
    from lerobot.rollout.strategies.piper_metrics import METRICS
    from test_piper_execution import EPISODE, make_context, review

    if not torch.cuda.is_available() or not EPISODE.is_dir():
        pytest.skip("needs CUDA and local archive")
    _, ws, rows = review(EPISODE)
    robot = robot_at_home(home_on_start=True)
    robot.config.output = tmp_path
    robot.root = tmp_path / "session"
    robot.root.mkdir()
    ctx = make_context(robot, rows, ws, False)
    ctx.runtime.shutdown_event = LinkedEvent(ctx.runtime.shutdown_event)
    ctx.runtime.cfg.strategy.save_episode = record
    ctx.runtime.cfg.duration = 0
    ctx.runtime.cfg.interactive = True
    frames = []
    for idx, row in enumerate(rows[:48]):
        name = f"{idx:06d}.png"
        rgb = cv2.cvtColor(cv2.imread(str(EPISODE / "rgb" / name)), cv2.COLOR_BGR2RGB)
        depth = cv2.imread(str(EPISODE / "depth" / name), cv2.IMREAD_UNCHANGED)
        frames.append(
            (
                SimpleNamespace(snapshot=SimpleNamespace(rgb=rgb, depth=depth)),
                np.asarray(row["state"], dtype=np.float32),
            )
        )
    slot = 0
    number = 0

    def observe():
        nonlocal slot, number
        slot = (
            max(slot + 100_000_000, time.monotonic_ns() - 110_000_000)
            if slot
            else time.monotonic_ns()
        )
        if time.monotonic_ns() - slot > 80_000_000:
            slot = time.monotonic_ns()
        time.sleep(max(0, slot - time.monotonic_ns()) / 1e9)
        capture, state = frames[number % len(frames)]
        number += 1
        metrics = dict.fromkeys(METRICS, 0.0) | {
            "planned_ns": slot,
            "depth_ns": slot,
            "rgb_ns": slot,
        }
        xyz, vec = robot.gpu_geometry(capture.snapshot.depth, state[12:15], metrics)
        metrics["observation_ready_ns"] = time.monotonic_ns()
        robot.sample = Observation(metrics, capture, state, xyz, vec)
        return {}

    robot.get_observation = observe
    observe()
    strategy = PiperStrategy(ctx.runtime.cfg.strategy)
    worker = None
    latencies = []
    waiting = []
    try:
        strategy.setup(ctx)
        session = InteractiveSession(strategy, ctx)
        ctrl = session.controller
        write = strategy.log.on_row

        def capture_step(row):
            write(row)
            if row["status"] == "waiting":
                waiting.append(len(latencies))
            if "sent_action" in row:
                latencies.append((row["sent_ns"] - row["depth_ns"]) * 1e-6)
                if len(latencies) == 16:
                    ctrl.command("pause")
                if len(latencies) == 32:
                    ctrl.command("end")

        strategy.log.on_row = capture_step
        worker = threading.Thread(target=ctrl.serve, daemon=True)
        worker.start()
        wait_for(lambda: ctrl.phase == Phase.READY or ctrl.failed, 10)
        assert not ctrl.failed, ctrl.failure_traceback
        assert [k for k, _ in robot.bus.packets] == [0x151, 0x155, 0x156, 0x157, 0x159]
        assert not ctrl.episode and not latencies
        assert ctrl.start()
        wait_for(lambda: ctrl.phase == Phase.PAUSED or ctrl.failed, 25)
        assert not ctrl.failed, ctrl.failure_traceback
        time.sleep(0.35)
        assert len(latencies) == 16 and ctrl.command("resume")
        wait_for(lambda: ctrl.phase == Phase.REVIEW or ctrl.failed, 10)
        assert not ctrl.failed, ctrl.failure_traceback
        assert ctrl.command("success")
        wait_for(lambda: ctrl.phase == Phase.HOME_REQUIRED)
        assert [k for k, _ in robot.bus.packets].count(0x150) == 2
    finally:
        if worker is not None:
            ctrl.stop()
            worker.join(20)
        strategy.teardown(ctx)
    assert not worker.is_alive() and not ctrl.failed, ctrl.failure_traceback
    assert set(waiting) == {0, 16}
    assert len(latencies) == 32
    assert not (robot.root / "predictions.jsonl").exists()
    print(
        f"archive record={record} n={len(latencies)} submit_ms={np.percentile(latencies, [50, 95, 99])}"
    )
    if record:
        folder = tmp_path / "task_000_pick_place" / "episode_000001"
        info = json.loads((folder / "metadata.json").read_text())
        saved = pq.read_table(folder / "frames.parquet").to_pylist()
        assert info["outcome"] == "success" and info["pause_count"] == 1
        assert sum(r["action_valid"] for r in saved) == 32
        assert any(r["phase"] == "paused" for r in saved)
        assert all(r["action"] is None for r in saved if r["phase"] != "running")
        assert (
            len(saved)
            == info["frame_count"]
            == len(list((folder / "depth").glob("*.png")))
        )
        assert info["dropped_images"] == 0
    else:
        assert not (tmp_path / "task_000_pick_place").exists()


def test_disable_between_segments_never_auto_enables():
    robot = robot_at_home()
    with robot.control(lambda: False):
        pass
    robot.bus.status = lambda **kw: (bytes.fromhex("0100010000000000"), False)
    with pytest.raises(MotionLockedError, match="lost P02"):
        robot.check_idle()
    with pytest.raises(PermissionError):
        robot.home(lambda: False)
    assert [k for k, _ in robot.bus.packets] == [0x151]


def test_unconfirmed_pause_is_terminal():
    session, strategy, robot = new_session()
    ctrl = session.controller
    robot.confirm_pause = Mock(side_effect=TimeoutError("no standstill"))
    strategy.run.side_effect = lambda ctx: ctrl.command("pause")
    assert ctrl.start()
    ctrl.serve()
    assert (
        ctrl.phase == Phase.FAULT
        and ctrl.failed
        and "no standstill" in ctrl.failure_traceback
    )
    assert not ctrl.command("resume") and not ctrl.reset()
    assert ctrl.results["fault"] == 1


@pytest.mark.parametrize("command", ["pause", "blur", "end"])
def test_p02_standby_after_pause_locks_out_resume_and_home(command):
    """Replay the status and angles from the single-target probe with no real bus."""
    session, strategy, robot = new_session()
    ctrl = session.controller
    goal = [-2.120, 0.0, 0.0, 5.638, 15.239, 9.807]
    final = [-2.078, 0.0, 0.0, 5.637, 15.219, 9.814]
    rec = Mock(active=False)
    ctrl.recorder = rec

    def run(ctx):
        with robot.control(ctx.runtime.shutdown_event.is_set):
            robot.sample.metrics["deadline_ns"] = time.monotonic_ns() + 100_000_000
            robot.send_action(
                dict(zip(target(), [*np.deg2rad(goal), 0.0], strict=True))
            )
            robot.bus.status = lambda: (bytes.fromhex("0100010001000000"), True)
            assert ctrl.command(command)
            robot.bus.snapshot = lambda: [
                Cycle(
                    time.monotonic_ns(), False, np.deg2rad(final), 0.0, dq=np.zeros(6)
                )
            ]
            robot.bus.status = lambda: (bytes.fromhex("0000010001000000"), True)

    strategy.run.side_effect = run
    assert ctrl.start()
    worker = threading.Thread(target=ctrl.serve, daemon=True)
    worker.start()
    try:
        wait_for(lambda: ctrl.phase == Phase.LOCKED and "0.042" in ctrl.message)
        assert worker.is_alive() and not ctrl.stopped
        assert "standby" in ctrl.message and "not at target" in ctrl.message
        assert "within 0.1 deg" in ctrl.message
        assert ctrl._segment_stop.is_set() and robot._motion_pending
        assert ctrl.results["fault"] == 1
        rec.end.assert_called_once_with("fault", 0, lock_reason=ctrl.lock_reason)
        strategy._engine.reset.assert_called()
        # Later good feedback neither restarts control nor permits a queued command.
        robot.bus.status = lambda: (bytes.fromhex("0100010000000000"), True)
        current = strategy.on_idle.call_count
        wait_for(lambda: strategy.on_idle.call_count > current + 1)
        assert ctrl.command("focus")
        for key in ("resume", "start", "space", "reset", "toggle", "success"):
            assert not ctrl.command(key)
        assert ctrl.phase == Phase.LOCKED and "standby" in ctrl.lock_reason
        with pytest.raises(PermissionError), robot.control(lambda: False):
            pytest.fail("driver must independently latch the loss of control")
    finally:
        ctrl.stop()
        worker.join(3)
    assert not worker.is_alive() and not ctrl.failed
    assert strategy.run.call_count == 1
    assert [key for key, _ in robot.bus.packets] == [
        0x151,
        0x155,
        0x156,
        0x157,
        0x159,
        0x150,
        0x150,
    ]


@pytest.mark.parametrize("home_on_start", [False, True])
def test_startup_with_unconfirmed_arrival_is_read_only(home_on_start: bool) -> None:
    session, strategy, robot = new_session(home_on_start=home_on_start)
    ctrl = session.controller
    robot.bus.status = lambda: (bytes.fromhex("0000010001000000"), True)
    worker = threading.Thread(target=ctrl.serve, daemon=True)
    worker.start()
    try:
        wait_for(lambda: ctrl.phase == Phase.LOCKED and "not at target" in ctrl.message)
        assert "error" not in ctrl.message  # no previous target in this process
        assert not ctrl.start() and not ctrl.reset() and not ctrl.command("resume")
        assert not ctrl.episode and not robot.bus.packets
        strategy.run.assert_not_called()
        robot.bus.failure = RuntimeError("receiver disconnected")
        wait_for(lambda: ctrl.stopped)
        assert ctrl.failed and ctrl.phase == Phase.FAULT
    finally:
        ctrl.stop()
        worker.join(3)
    assert not worker.is_alive() and not robot.bus.packets


def test_standby_cannot_be_hidden_by_later_can_mode():
    robot = robot_at_home()
    robot.bus.status = Mock(
        side_effect=[(bytes.fromhex("0000010001000000"), True)]
        + [(bytes.fromhex("0100010000000000"), True)] * 100
    )
    with pytest.raises(MotionLockedError, match="standby"):
        robot._wait_still(timeout=0.5)
    assert robot.bus.status.call_count > 2 and not robot.bus.packets


@pytest.mark.parametrize("partial", [False, True])
def test_mode_loss_at_dispatch_never_finishes_a_partial_target(partial):
    session, strategy, robot = new_session()
    ctrl = session.controller

    def run(ctx):
        with robot.control(ctx.runtime.shutdown_event.is_set):
            robot.sample.metrics["deadline_ns"] = time.monotonic_ns() + 100_000_000
            before = [(bytes.fromhex("0100010000000000"), True)] if partial else []
            robot.bus.status = Mock(
                side_effect=before + [(bytes.fromhex("0000010001000000"), True)] * 100
            )
            robot.send_action(target())

    strategy.run.side_effect = run
    assert ctrl.start()
    worker = threading.Thread(target=ctrl.serve, daemon=True)
    worker.start()
    try:
        wait_for(lambda: ctrl.phase in (Phase.FAULT, Phase.LOCKED))
        assert ctrl.phase == (Phase.FAULT if partial else Phase.LOCKED)
        assert not ctrl.reset() and not ctrl.command("resume")
    finally:
        ctrl.stop()
        worker.join(3)
    assert not worker.is_alive()
    assert ctrl.failed == partial
    expected = [0x151, 0x155, 0x150, 0x150] if partial else [0x151]
    assert [k for k, _ in robot.bus.packets] == expected


@pytest.mark.parametrize(
    "error_deg,arrived,allowed",
    [
        (0.999, True, True),
        (1.000, True, True),
        (1.001, True, False),
        (0.042, False, False),
    ],
)
def test_home_requires_position_tolerance_and_arrival(error_deg, arrived, allowed):
    robot = robot_at_home()
    robot.bus.snapshot = lambda: [
        Cycle(
            time.monotonic_ns(),
            False,
            np.deg2rad([0, 0, 0, 0, error_deg, 0]),
            0.012,
            dq=np.zeros(6),
        )
    ]
    # Shorten the test clock only. Both real SDK control groups go to MemoryBus.
    wait = robot._wait_still
    robot._wait_still = lambda **kw: wait(**(kw | {"timeout": 0.35}))
    send = robot.bus.send

    def submit(key, payload):
        send(key, payload)
        if key == 0x157 and not arrived:
            robot.bus.status = lambda: (bytes.fromhex("0100010001000000"), True)

    robot.bus.send = submit
    if allowed:
        robot.home(lambda: False)
    else:
        with pytest.raises(MotionLockedError, match="home"):
            robot.home(lambda: False)
    assert (0x159 in dict(robot.bus.packets)) == allowed
    expected = "within" if error_deg <= 1 else "outside"
    assert f"{expected} 1 deg" in robot.monitor_status()


def test_actual_session_with_console_and_aborted_trial():
    import os

    session, strategy, _ = new_session()
    fd, out = os.pipe()
    with os.fdopen(fd) as reader, os.fdopen(out, "w", buffering=1) as writer:
        live = InteractiveSession(
            strategy, session.controller._ctx, input_stream=reader
        )
        worker = threading.Thread(target=live.run, daemon=True)
        worker.start()
        try:
            writer.write("/start\n")
            wait_for(lambda: strategy.run.call_count == 1)
            writer.write("/pause\n")
            wait_for(lambda: live.controller.phase == Phase.PAUSED)
            writer.write("/end\n")
            wait_for(lambda: live.controller.phase == Phase.REVIEW)
            writer.write("/reset\n")
            wait_for(lambda: live.controller.phase == Phase.READY)
            assert live.controller.results["aborted"] == 1
            assert not live.controller.command("resume")
        finally:
            writer.write("/stop\n")
            worker.join(3)
    assert not worker.is_alive() and not live.controller.failed


def test_hidden_tk_paints_all_live_states():
    """Exercise real Tk color parsing and photo objects on a desktop, without showing a window."""
    from test_piper_recorder import sample

    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"Tk display unavailable: {exc}")
    root.withdraw()
    geometry = SimpleNamespace(lower=np.zeros(3), upper=np.ones(3), depth_scale=0.001)
    try:
        with (
            patch("tkinter.Tk", return_value=root),
            patch("torch.cuda.get_device_name", return_value="mock"),
        ):
            ui = ShadowPreview(threading.Event(), geometry, execution=True)
            session, _, robot = new_session(ui)
        ctrl = session.controller
        obs = sample(0, sent=False)
        obs.xyz = np.zeros((2048, 3))
        obs.vectors = np.zeros((2048, 4))
        robot.latest = obs
        for phase in Phase:
            ctrl.phase = phase
            worker = threading.Thread(target=ui.update, args=(obs, None, 0.0))
            worker.start()
            worker.join(2)
            assert not worker.is_alive()
            ui.refresh(ctrl)
            assert (
                ui._bar_state[0] == phase
                and ui.photo.width() == 960
                and ui.photo.height() == 796
            )
            if phase == Phase.LOCKED:
                previous = ui.photo
                robot.latest = sample(1, sent=False)
                robot.latest.xyz = obs.xyz
                robot.latest.vectors = obs.vectors
                ctrl.message = "P02 entered standby during stop"
                ui.refresh(ctrl)
                assert (
                    ui.photo is not previous and ui._status.cget("text") == ctrl.message
                )
                assert not ctrl.command("toggle") and not ctrl.reset()
        ctrl.phase = Phase.RUNNING
        ui._focus(True)
        ui._focus(False)
        assert ctrl.phase == Phase.PAUSING
    finally:
        root.destroy()
