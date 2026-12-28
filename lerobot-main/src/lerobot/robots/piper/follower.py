"""Explicitly armed P02 driver. Connection and observation never submit a frame."""

from __future__ import annotations

import math
import struct
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import NoReturn

import numpy as np

from lerobot.common.piper import ACTION_JOINT, ACTION_NAMES

from ..config import RobotConfig
from .control_bus import ControlBus
from .observer import PiperObserver, PiperObserverConfig
from .stream import Cycle

KEYS = ACTION_NAMES[ACTION_JOINT]
_JOINT_IDS = (0x155, 0x156, 0x157)
_ENCODER_LOCK = threading.Lock()
_HOME_TOLERANCE = math.radians(1.0)
_HOME_WIDTH_TOLERANCE = 0.001
_TRACKING_TOLERANCE = math.radians(0.1)
_STABLE_NS = 200_000_000
_REVIEW_TIMEOUT_NS = 5_000_000_000


class MotionCancelledError(PermissionError):
    """A user revoked permission before any part of a target was sent."""


class MotionLockedError(RuntimeError):
    """Control cannot restart in this session, but healthy feedback can still be displayed."""


@dataclass(frozen=True)
class HomeReadiness:
    """Position errors require R. Unsettled feedback only blocks a new start."""

    deviation: str | None = None
    settling: str | None = None


@RobotConfig.register_subclass("piper_follower")
@dataclass(kw_only=True)
class PiperFollowerConfig(PiperObserverConfig):
    allow_motion: bool = False
    speed_percent: int = 10
    ee_speed_percent: int = 10
    gripper_effort: int | None = None  # SDK units of 0.001 N m. None omits gripper TX.
    home_on_start: bool = False
    home_joint_deg: list[float] | None = None
    home_gripper_width_mm: float | None = None
    home_speed_percent: int = 10

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.speed_percent) is not int or not 1 <= self.speed_percent <= 100:
            raise ValueError("speed_percent must be an integer in [1, 100]")
        if type(self.ee_speed_percent) is not int or not 1 <= self.ee_speed_percent <= 100:
            raise ValueError("ee_speed_percent must be an integer in [1, 100]")
        if self.gripper_effort is not None and (
            type(self.gripper_effort) is not int or not 0 <= self.gripper_effort <= 5000
        ):
            raise ValueError("gripper_effort must be in [0, 5000] SDK units")
        if type(self.home_speed_percent) is not int or not 1 <= self.home_speed_percent <= 100:
            raise ValueError("home_speed_percent must be an integer in [1, 100]")
        if type(self.home_on_start) is not bool or (self.home_on_start and self.home_joint_deg is None):
            raise ValueError("home_on_start must be a boolean and requires a configured home when enabled")
        if (self.home_joint_deg is not None or self.home_gripper_width_mm is not None) and (
            self.home_joint_deg is None
            or len(self.home_joint_deg) != 6
            or self.home_gripper_width_mm is None
            or not all(
                type(v) in (int, float) and math.isfinite(v)
                for v in (*self.home_joint_deg, self.home_gripper_width_mm)
            )
            or self.home_gripper_width_mm < 0
        ):
            raise ValueError("home requires six finite angles and a nonnegative gripper width")

    def require_motion(self) -> None:
        if self.single_arm is not True or self.allow_motion is not True:
            raise PermissionError("P02 execution requires explicit single_arm and allow_motion")


class _FrameBuffer:
    """V3 calls SendCanMessage internally and only logs transport errors.

    Stage the real SDK payloads first. The single SocketCAN owner submits them
    with a timeout and propagates any failure, including a partial joint write.
    """

    class CAN_STATUS:  # noqa: N801 - the V3 transport interface uses this name
        SEND_MESSAGE_SUCCESS = object()

    def __init__(self) -> None:
        self.frames: list[tuple[int, bytes]] = []

    def SendCanMessage(self, arbitration_id: int, data: bytes) -> object:  # noqa: N802 - SDK callback
        self.frames.append((arbitration_id, bytes(data)))
        return self.CAN_STATUS.SEND_MESSAGE_SUCCESS


def _encode(ids: tuple[int, ...], encode: Callable) -> list[tuple[int, bytes]]:
    from piper_sdk import C_PiperInterface_V3

    # V3 0.7.0a1 caches by name. Never share the shadow instance or a live driver.
    with _ENCODER_LOCK:
        sdk = C_PiperInterface_V3(
            can_name="piper-encoder-no-can",
            can_auto_init=False,
            start_sdk_joint_limit=True,
            start_sdk_gripper_limit=True,
        )
        if sdk._arm_can is not None or not sdk._start_sdk_joint_limit or not sdk._start_sdk_gripper_limit:
            raise RuntimeError("unexpected V3 encoder transport or SDK limits")
        buffer = _FrameBuffer()
        sdk._arm_can = buffer
        try:
            encode(sdk)
        finally:
            sdk._arm_can = None
    if tuple(key for key, _ in buffer.frames) != ids or any(len(data) != 8 for _, data in buffer.frames):
        raise RuntimeError("unexpected V3 command group")
    return buffer.frames


class PiperFollower(PiperObserver):
    name = "piper_follower"
    log_prefix = "execution"
    config_class = PiperFollowerConfig
    config: PiperFollowerConfig

    # Feedback limits for standstill only, independent of target tracking and zero calibration.
    STILL_SPEED_RAD_S = 0.1
    STILL_JOINT_SPAN_DEG = 0.2

    def __init__(self, config: PiperFollowerConfig):
        super().__init__(config)
        self._active = False
        self._cancel: Callable[[], bool] | None = None
        self._finish_current: Callable[[], bool] | None = None
        self._last_slot = -1
        self._failed = False
        self._tx_lock = threading.Lock()
        self._motion_pending = False
        self._pause_ns = 0
        self._homing = False
        self._home_confirmed = False
        self._home_deviation: str | None = None
        self.home_progress_ns: dict[str, int] = {}
        self._configured_once = False
        self._review_confirmed_ns = 0
        self._review_wait_ns: int | None = None
        self._stop_frames: list[tuple[int, bytes]] = []
        self._joint_goal: np.ndarray | None = None
        self._goal_tolerance = _TRACKING_TOLERANCE

    def _lock_motion(self, reason: str) -> NoReturn:
        self._failed = True
        raise MotionLockedError(reason)

    def monitor_status(self) -> str:
        """Read-only diagnostics. A small tracking error never authorizes another segment."""
        status, enabled = self.bus.status()
        sample = self.bus.snapshot()[-1]
        mode = "CAN MOVE J" if status[2] == 1 else f"CAN mode {status[2]}"
        if status[0] == 0:
            mode = "standby"
        drive = "enabled" if enabled else "not all enabled"
        arrival = "not at target" if status[4] else "at target"
        parts = [mode, drive, arrival]
        if self._joint_goal is not None and not sample.reason and sample.q is not None:
            error = float(np.max(np.abs(sample.q - self._joint_goal)))
            within = "within" if error <= self._goal_tolerance else "outside"
            limit = math.degrees(self._goal_tolerance)
            parts.append(f"max error {math.degrees(error):.3f} deg ({within} {limit:g} deg)")
        return " | ".join(parts)

    def _open_bus(self, offset: int) -> ControlBus:
        self.config.require_motion()
        return ControlBus(self.config.interface, offset)

    def _check(self, *, partial_target: bool = False) -> None:
        self.config.require_motion()
        if not self.is_connected or self._failed or self._cancel is None:
            raise PermissionError("no active P02 control session")
        if self._failure or self.bus.failure:
            raise RuntimeError("P02 observation failure") from (self._failure or self.bus.failure)
        # A normal end may finish only the J7 already on the wire. Urgent
        # cancellation, transport checks and the slot deadline still apply per frame.
        if self._cancel() and not (
            partial_target and not self._pause_ns and self._finish_current and self._finish_current()
        ):
            raise MotionCancelledError("P02 motion revoked")

    def configure(self) -> None:
        """Configure a permitted home or policy segment after warmup. Confirm fresh drive replies."""
        self._check()
        if self.config.home_on_start and not (self._homing or self._home_confirmed):
            raise PermissionError("P02 startup home has not been confirmed")
        self.bus.check_link()
        latest = self.bus.snapshot()[-1]
        if latest.reason:
            raise RuntimeError("incomplete initial P02 feedback")
        status, enabled = self.bus.status()
        if self._stop_frames:
            self._check_idle_status(status, enabled)
        if not enabled:
            self._control(0x471, lambda sdk: sdk.EnableArm(7))
            since = time.monotonic_ns()
            while not self.bus.status(since=since)[1]:
                self._check()
                if time.monotonic_ns() - since > 2_000_000_000:
                    raise TimeoutError("P02 did not confirm six enabled drives")
                time.sleep(0.005)
        self._control(
            0x151,
            lambda sdk: sdk.MotionCtrl_2(
                ctrl_mode=1,
                move_mode=1,
                move_spd_rate_ctrl=self.config.home_speed_percent
                if self._homing
                else self.config.speed_percent,
                is_mit_mode=0,
            ),
        )
        since = time.monotonic_ns()
        while time.monotonic_ns() - since < 2_000_000_000:
            self._check()
            status, enabled = self.bus.status(since=since)
            if enabled and status[0] == status[2] == 1:
                self._configured_once = True
                return
            time.sleep(0.005)
        self._lock_motion("P02 did not confirm all six drives enabled and CAN MOVE J")

    def _control(self, key: int, encode: Callable) -> None:
        (frame,) = _encode((key,), encode)
        with self._tx_lock:
            self._check()
            self.bus.send(*frame)

    @contextmanager
    def control(
        self,
        cancelled: Callable[[], bool],
        *,
        finish_current: Callable[[], bool] | None = None,
    ) -> Iterator[None]:
        """Revoke local TX on every exit. No home, clear-error, disable or re-enable on teardown."""
        if self._cancel is not None:
            raise RuntimeError("P02 control already active")
        self._cancel = cancelled
        self._finish_current = finish_current
        try:
            self.configure()
            self._active = True
            yield
        except MotionCancelledError:
            raise
        except BaseException:
            self._failed = True
            raise
        finally:
            self._active = False
            self._cancel = None
            self._finish_current = None

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        """Accept exactly one physical J7 per live slot. No interpolation or custom clipping."""
        self._check()
        if set(action) != set(KEYS) or not all(math.isfinite(action[k]) for k in KEYS):
            raise ValueError("expected finite q1..q6 in rad and gripper_width in m")
        joints = tuple(round(math.degrees(action[k]) * 1000) for k in KEYS[:6])
        width = round(action[KEYS[6]] * 1_000_000)
        return self._submit(joints, width if self.config.gripper_effort is not None else None)

    def _submit(self, joints: tuple[int, ...] | None, width: int | None) -> dict[str, float]:
        self._check()
        if not self._active or self.sample is None or self.sample.state is None:
            raise PermissionError("no active observation")
        row = self.sample.metrics
        if row["status"] != "valid" or row["planned_ns"] <= self._last_slot:
            raise RuntimeError("invalid or repeated P02 slot")
        self._last_slot = row["planned_ns"]
        ids = (_JOINT_IDS if joints is not None else ()) + ((0x159,) if width is not None else ())
        if not ids or (width is not None and self.config.gripper_effort is None):
            raise ValueError("missing P02 command or gripper effort")

        def encode(sdk) -> None:
            if joints is not None:
                sdk.JointCtrl(*joints)
            if width is not None:
                sdk.GripperCtrl_V3(width, self.config.gripper_effort, gripper_code=1, set_zero=0)

        frames = _encode(ids, encode)
        # Derive logged/returned targets from the serialized, SDK-limited payload.
        applied = {}
        if joints is not None:
            angles = struct.unpack(">6i", b"".join(data for _, data in frames[:3]))
            applied.update({k: math.radians(v / 1000) for k, v in zip(KEYS[:6], angles, strict=True)})
        if width is not None:
            applied[KEYS[6]] = struct.unpack(">i", frames[-1][1][:4])[0] / 1_000_000
        sample = self.bus.snapshot()[-1]
        if sample.reason:
            raise RuntimeError("incomplete P02 feedback at dispatch")
        row["submitted_ids"] = []
        self._send_targets(frames, row)
        row.update(sent_action=applied, sent_ns=time.monotonic_ns())
        if joints is not None:
            self._joint_goal = np.array([applied[k] for k in KEYS[:6]])
            self._goal_tolerance = _TRACKING_TOLERANCE
        return applied

    def _send_targets(self, frames: list[tuple[int, bytes]], row: dict) -> None:
        try:
            for key, data in frames:
                # Serialize each individual frame with the urgent stop path. A revoked
                # group is never completed by a later step.
                with self._tx_lock:
                    self._write_target(key, data, row)
        except MotionCancelledError as exc:
            if row["submitted_ids"]:
                self._failed = True
                raise RuntimeError("partial P02 target interrupted") from exc
            raise
        except BaseException:
            self._failed = True
            raise

    def _write_target(self, key: int, data: bytes, row: dict) -> None:
        status, enabled = self.bus.status()
        row["controller_status"] = status.hex()
        if not enabled:
            raise RuntimeError("P02 lost enable at dispatch")
        if status[0] != 1 or status[2] != 1:
            if row.get("submitted_ids"):
                raise RuntimeError("P02 lost CAN MOVE J during a partial target")
            self._lock_motion("P02 lost CAN MOVE J before target dispatch")
        self._check(partial_target=bool(row["submitted_ids"]))
        now = time.monotonic_ns()
        if now >= row["deadline_ns"]:
            raise TimeoutError("P02 slot expired at dispatch")
        row.setdefault("send_ns", now)
        self._motion_pending = True
        self.bus.send(key, data)
        row["submitted_ids"].append(key)

    def prepare_interaction(self) -> None:
        """Pre-encode V3 stop requests without sending or enabling anything."""
        self._home_confirmed = False
        if self.config.home_on_start:
            self.config.require_motion()

        def stop(sdk) -> None:
            sdk.MotionCtrl_1(track_ctrl=1)  # Pause the plan.
            sdk.MotionCtrl_1(track_ctrl=6)  # Terminate it. Never continue a saved trajectory.

        self._stop_frames = _encode((0x150, 0x150), stop)
        if [data for _, data in self._stop_frames] != [bytes([0, i]) + bytes(6) for i in (1, 6)]:
            raise RuntimeError("unexpected PiPER SDK track control encoding")
        if self.config.home_on_start or self.config.home_joint_deg is not None:
            self._home_target()

    def request_pause(self) -> None:
        """Call only AFTER revoking the current segment. Never wait for images or RTC here."""
        with self._tx_lock:
            if not self._motion_pending or self._pause_ns:
                return
            self.config.require_motion()
            if not self._stop_frames or not self.is_connected or self.bus.failure:
                raise RuntimeError("cannot request P02 planning stop")
            self._pause_ns = time.monotonic_ns()
            for frame in self._stop_frames:
                self.bus.send(*frame)

    def _check_idle_status(self, status: bytes, enabled: bool) -> None:
        if self._configured_once and (not enabled or status[0] != 1 or status[2] != 1):
            self._lock_motion("lost P02 enable or control mode between segments")
        if status[4] != 0:
            self._lock_motion("P02 arrival not confirmed before a new segment")

    def check_idle(self) -> None:
        """Losing a drive while paused is a fault. Never silently re-enable on resume."""
        if self.config.allow_motion and self._stop_frames:
            self._check_idle_status(*self.bus.status())

    def begin_review(self) -> None:
        """Arm the read-only arrival check only after a confirmed end or completed home."""
        self._review_confirmed_ns = time.monotonic_ns()
        self._review_wait_ns = None

    def review_ready(self) -> bool:
        return self._arrival_wait("during review") is None

    def _arrival_wait(self, context: str) -> str | None:
        """Return a reason to keep waiting, with a single deadline for all arrival edges."""
        if not self._configured_once or not self._review_confirmed_ns:
            self.check_idle()
            return None
        now = time.monotonic_ns()
        status, enabled, arrived_since, control_lost = self.bus.review_status()
        if not enabled or status[0] != 1 or status[2] != 1 or control_lost > self._review_confirmed_ns:
            self._lock_motion(f"lost P02 enable or control mode {context}")
        if status[4] not in (0, 1):
            self._lock_motion(f"unexpected P02 arrival status {context}")
        if self._review_wait_ns is None:
            if status[4] == 0 and arrived_since <= self._review_confirmed_ns:
                return None
            self._review_wait_ns = now
        reason = "controller reports not at target"
        if status[4] == 0:
            _, reason = self.stationary_window(
                self.bus.snapshot(), max(self._review_wait_ns, arrived_since), check_width=True
            )
        if now - self._review_wait_ns >= _REVIEW_TIMEOUT_NS:
            detail = reason or "confirmation window completed too late"
            self._lock_motion(f"P02 arrival or standstill unconfirmed for 5 s {context} ({detail})")
        if reason:
            return f"Rechecking arrival {context} ({reason})"
        self._review_confirmed_ns = now
        self._review_wait_ns = None
        return None

    @classmethod
    def exceeds_still_span(cls, span_deg: float) -> bool:
        # Subtracting two nonzero angles can put an exact 0.2 deg span just above the limit.
        return span_deg > cls.STILL_JOINT_SPAN_DEG + 1e-12

    @classmethod
    def stationary_window(
        cls, samples: list[Cycle], since_ns: int = 0, *, check_width: bool = False
    ) -> tuple[np.ndarray | None, str]:
        """Inspect the newest contiguous 200 ms, entirely after this request."""
        recent: list[Cycle] = []
        for cycle in reversed(samples):
            if cycle.ns < since_ns:
                break
            recent.append(cycle)
            if recent[0].ns - cycle.ns >= _STABLE_NS:
                break
        if len(recent) < 2 or recent[0].ns - recent[-1].ns < _STABLE_NS:
            return None, "less than 200 ms of new feedback"
        gaps = np.diff([s.ns for s in reversed(recent)])
        if np.min(gaps) <= 0 or np.max(gaps) > 50_000_000:
            return (
                None,
                f"feedback intervals {gaps.min() / 1e6:.2f} to {gaps.max() / 1e6:.2f} ms",
            )
        if any(s.reason or s.q is None or s.dq is None for s in recent):
            return None, "incomplete feedback"
        angles = np.rad2deg([s.q for s in recent])
        speeds = np.abs([s.dq for s in recent])
        if not np.isfinite(angles).all() or not np.isfinite(speeds).all():
            return None, "nonfinite feedback"
        peak = speeds.max(axis=0)
        span = np.ptp(angles, axis=0)
        if peak.max() > cls.STILL_SPEED_RAD_S:
            return None, (
                f"J{peak.argmax() + 1} speed {peak.max():.3f} rad/s exceeds {cls.STILL_SPEED_RAD_S:.3f}"
            )
        if cls.exceeds_still_span(float(span.max())):
            return None, (
                f"J{span.argmax() + 1} span {span.max():.3f} deg exceeds {cls.STILL_JOINT_SPAN_DEG:.3f}"
            )
        if check_width:
            widths = np.array([s.width for s in recent])
            if not np.isfinite(widths).all() or np.ptp(widths) > 0.0005:
                return None, "gripper feedback invalid or span exceeds 0.5 mm"
        return angles[0], ""

    def home_readiness(self, *, settling: bool) -> HomeReadiness:
        """Check an already completed home while waiting for a new trial. Never command motion."""
        if not self._home_confirmed:
            self.check_idle()
            return HomeReadiness(deviation="Home has not been confirmed")
        wait = self._arrival_wait("after home")
        angles, width = self._home_target()
        samples = self.bus.snapshot()
        actual = samples[-1]
        if (
            actual.reason
            or actual.q is None
            or actual.dq is None
            or not np.isfinite(actual.q).all()
            or not np.isfinite(actual.dq).all()
            or not math.isfinite(actual.width)
        ):
            raise RuntimeError("invalid P02 feedback while checking the home pose")
        errors = np.abs(actual.q - angles)
        joint = int(np.argmax(errors))
        # A return to the nominal pose during the arrival recheck must not erase observed drift.
        if errors[joint] > _HOME_TOLERANCE:
            self._home_deviation = f"J{joint + 1} is {math.degrees(errors[joint]):.3f} deg from home"
        elif abs(actual.width - width) > _HOME_WIDTH_TOLERANCE:
            self._home_deviation = f"Gripper is {abs(actual.width - width) * 1000:.2f} mm from home"
        if wait:
            return HomeReadiness(settling=wait)
        if self._home_deviation:
            return HomeReadiness(deviation=self._home_deviation)
        if settling:
            pose, reason = self.stationary_window(samples)
            if pose is None:
                return HomeReadiness(settling=reason)
        elif np.max(np.abs(actual.dq)) > self.STILL_SPEED_RAD_S:
            axis = int(np.argmax(np.abs(actual.dq)))
            return HomeReadiness(settling=f"J{axis + 1} speed {abs(actual.dq[axis]):.3f} rad/s")
        return HomeReadiness()

    def confirm_pause(self, on_wait: Callable[[], None] | None = None) -> None:
        """Finish a revoked segment. Submission alone cannot establish standstill."""
        self.request_pause()
        if self._pause_ns:
            self._wait_still(timeout=2.0, on_wait=on_wait)
            with self._tx_lock:
                self._motion_pending = False
                self._pause_ns = 0

    def confirm_end(
        self,
        requested_ns: int,
        finishing_trial: Callable[[], bool],
        on_wait: Callable[[], None] | None = None,
    ) -> bool:
        """Observe the last goal without changing the controller's plan. A pause takes precedence."""
        if not finishing_trial():
            return False
        if not self._motion_pending:
            # Already paused, or ended before the first target.
            self.check_idle()
            return True
        if not self._wait_still(
            timeout=2.0, on_wait=on_wait, requested_ns=requested_ns, finishing_trial=finishing_trial
        ):
            return False
        with self._tx_lock:
            if self._pause_ns or not finishing_trial():
                return False
            self._motion_pending = False
            return True

    def _wait_still(
        self,
        *,
        timeout: float,
        angles: np.ndarray | None = None,
        width: float | None = None,
        on_wait: Callable[[], None] | None = None,
        requested_ns: int | None = None,
        finishing_trial: Callable[[], bool] | None = None,
    ) -> bool:
        start = time.monotonic_ns()
        deadline = (start if requested_ns is None else requested_ns) + timeout * 1e9
        first = None
        last = start
        arrival_since = None
        standby_seen = False
        stopping = angles is None
        while time.monotonic_ns() < deadline:
            if finishing_trial is not None and not finishing_trial():
                return False
            if not stopping:
                self._check()
            if on_wait is not None:
                on_wait()
            status, enabled = self.bus.status()
            actual = self.bus.snapshot()[-1]
            if actual.reason or not enabled:
                raise RuntimeError("lost P02 feedback or enable")
            if stopping and status[0] == 0:
                if finishing_trial is not None:
                    self._lock_motion("P02 entered standby during normal end")
                # Standby can precede the end of motion. Keep observing, but never
                # let a later mode change silently restore control in this session.
                standby_seen = True
            elif status[0] != 1 or status[2] != 1:
                self._lock_motion(
                    "P02 lost CAN MOVE J during stop" if stopping else "P02 lost CAN MOVE J during home"
                )
            if status[4] != 0:
                arrival_since = None
            if actual.ns > last:
                # A pause may interrupt a move far from its target. Only home
                # requires convergence to a specific commanded joint position.
                if status[4] == 0 and arrival_since is None:
                    arrival_since = actual.ns
                if (
                    actual.dq is None
                    or actual.q is None
                    or not np.isfinite(actual.dq).all()
                    or not np.isfinite(actual.q).all()
                    or not math.isfinite(actual.width)
                    or np.max(np.abs(actual.dq)) > self.STILL_SPEED_RAD_S
                    or (angles is not None and np.max(np.abs(actual.q - angles)) > _HOME_TOLERANCE)
                    or (width is not None and abs(actual.width - width) > _HOME_WIDTH_TOLERANCE)
                ):
                    first = None
                elif (
                    first is None or actual.ns - last > 50_000_000 or abs(actual.width - first.width) > 0.0005
                ):
                    first = actual
                    low = high = actual.q
                else:
                    # Count motion on both sides of the first reading, as in stationary_window.
                    low = np.minimum(low, actual.q)
                    high = np.maximum(high, actual.q)
                    if self.exceeds_still_span(math.degrees(np.max(high - low))):
                        first = actual
                        low = high = actual.q
                    elif actual.ns - first.ns >= _STABLE_NS:
                        if standby_seen:
                            self._lock_motion("P02 entered standby during stop")
                        if arrival_since is not None and actual.ns - arrival_since >= _STABLE_NS:
                            if time.monotonic_ns() < deadline:
                                return True
                            break
                last = actual.ns
            time.sleep(0.005)
        if standby_seen:
            self._lock_motion("P02 entered standby, stop unconfirmed")
        if finishing_trial is not None:
            if not finishing_trial():
                return False
            self._lock_motion(f"P02 normal end or controller arrival unconfirmed after {timeout:g} s")
        if stopping:
            self._lock_motion(f"P02 stop or controller arrival unconfirmed after {timeout:g} s")
        stage = "joints" if width is None else "gripper"
        self._lock_motion(f"P02 home position or opening unconfirmed at {stage} stage after {timeout:g} s")

    def _home_target(self) -> tuple[np.ndarray, float]:
        cfg = self.config
        if cfg.home_joint_deg is None or cfg.home_gripper_width_mm is None or cfg.gripper_effort is None:
            raise ValueError("missing home pose, opening or effort")
        goal = [*np.deg2rad(cfg.home_joint_deg), cfg.home_gripper_width_mm / 1000]
        limited = self.sdk_limits.apply(goal)
        if not np.allclose(goal, limited, rtol=0, atol=[*[math.radians(0.00051)] * 6, 0.00000051]):
            raise ValueError("home target would be clipped by the SDK")
        return np.asarray(limited[:6]), limited[6]

    def home(self, cancelled: Callable[[], bool]) -> None:
        """Startup and R share one move outside RTC. Verify the arm before moving the gripper."""
        self.home_progress_ns.clear()
        angles, width = self._home_target()
        if self._motion_pending or self._active:
            raise RuntimeError("cannot home with a pending motion")
        joints = tuple(round(math.degrees(v) * 1000) for v in angles)
        joint_frames = _encode(_JOINT_IDS, lambda sdk: sdk.JointCtrl(*joints))
        grip_frames = _encode(
            (0x159,),
            lambda sdk: sdk.GripperCtrl_V3(
                round(width * 1e6), self.config.gripper_effort, gripper_code=1, set_zero=0
            ),
        )
        self._home_confirmed = False
        self._homing = True
        try:
            with self.control(cancelled):
                for group, opening in ((joint_frames, None), (grip_frames, width)):
                    if self.bus.snapshot()[-1].reason:
                        raise RuntimeError("invalid P02 home feedback")
                    self._send_targets(
                        group, {"submitted_ids": [], "deadline_ns": time.monotonic_ns() + 100_000_000}
                    )
                    stage = "joints" if opening is None else "gripper"
                    self.home_progress_ns[f"{stage}_sent"] = time.monotonic_ns()
                    if opening is None:
                        self._joint_goal = angles
                        self._goal_tolerance = _HOME_TOLERANCE
                    self._wait_still(timeout=15.0, angles=angles, width=opening)
                    self.home_progress_ns[f"{stage}_confirmed"] = time.monotonic_ns()
                with self._tx_lock:
                    self._check()
                    self._motion_pending = False
                    self._home_confirmed = True
                    self._home_deviation = None
                    self.begin_review()
        finally:
            self._homing = False

    def disconnect(self) -> None:
        self._home_confirmed = False
        self._active = False
        self._cancel = None
        self._finish_current = None
        super().disconnect()
