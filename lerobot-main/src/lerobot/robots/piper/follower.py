"""Explicitly armed P02 driver. Connection and observation never submit a frame."""

from __future__ import annotations

import math
import struct
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from lerobot.common.piper import ACTION_JOINT, ACTION_NAMES

from ..config import RobotConfig
from .control_bus import ControlBus
from .observer import PiperObserver, PiperObserverConfig

KEYS = ACTION_NAMES[ACTION_JOINT]
_JOINT_IDS = (0x155, 0x156, 0x157)
_ENCODER_LOCK = threading.Lock()


@RobotConfig.register_subclass("piper_follower")
@dataclass(kw_only=True)
class PiperFollowerConfig(PiperObserverConfig):
    allow_motion: bool = False
    speed_percent: int = 10
    gripper_effort: int | None = None  # SDK units of 0.001 N m. None omits gripper TX.

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.speed_percent) is not int or not 1 <= self.speed_percent <= 100:
            raise ValueError("speed_percent must be an integer in [1, 100]")
        if self.gripper_effort is not None and (
            type(self.gripper_effort) is not int or not 0 <= self.gripper_effort <= 5000
        ):
            raise ValueError("gripper_effort must be in [0, 5000] SDK units")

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

    def __init__(self, config: PiperFollowerConfig):
        super().__init__(config)
        self._active = False
        self._cancel: Callable[[], bool] | None = None
        self._last_slot = -1
        self._failed = False

    def _open_bus(self, offset: int) -> ControlBus:
        self.config.require_motion()
        return ControlBus(self.config.interface, offset)

    def _check(self) -> None:
        self.config.require_motion()
        if not self.is_connected or self._failed or self._cancel is None or self._cancel():
            raise PermissionError("no active P02 control session")
        if self._failure or self.bus.failure:
            raise RuntimeError("P02 observation failure") from (self._failure or self.bus.failure)

    def configure(self) -> None:
        """Called only on deliberate start, after policy warmup. Confirm fresh drive replies."""
        self._check()
        self.bus.check_link()
        latest = self.bus.snapshot()[-1]
        if latest.reason:
            raise RuntimeError("incomplete initial P02 feedback")
        _, enabled = self.bus.status()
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
                move_spd_rate_ctrl=self.config.speed_percent,
                is_mit_mode=0,
            ),
        )
        since = time.monotonic_ns()
        while time.monotonic_ns() - since < 2_000_000_000:
            self._check()
            status, enabled = self.bus.status(since=since)
            if enabled and status[0] == status[2] == 1:
                return
            time.sleep(0.005)
        raise TimeoutError("P02 did not confirm all six drives enabled and CAN MOVE J")

    def _control(self, key: int, encode: Callable) -> None:
        (frame,) = _encode((key,), encode)
        self._check()
        self.bus.send(*frame)

    @contextmanager
    def control(self, cancelled: Callable[[], bool]) -> Iterator[None]:
        """Revoke local TX on every exit. No home, clear-error, disable or re-enable on teardown."""
        if self._cancel is not None:
            raise RuntimeError("P02 control already active")
        self._cancel = cancelled
        try:
            self.configure()
            self._active = True
            yield
        except BaseException:
            self._failed = True
            raise
        finally:
            self._active = False
            self._cancel = None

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
        try:
            for key, data in frames:
                status, enabled = self.bus.status()
                row["controller_status"] = status.hex()
                if not enabled or status[0] != 1 or status[2] != 1:
                    raise RuntimeError("P02 lost enable or CAN MOVE J")
                self._check()
                now = time.monotonic_ns()
                if now >= row["deadline_ns"]:
                    raise TimeoutError("P02 slot expired at dispatch")
                row.setdefault("send_ns", now)
                self.bus.send(key, data)
                row["submitted_ids"].append(key)
        except BaseException:
            self._failed = True
            raise
        row.update(sent_action=applied, sent_ns=time.monotonic_ns())
        return applied

    def disconnect(self) -> None:
        self._active = False
        self._cancel = None
        super().disconnect()
