"""Read-only RGB-D/P02 source for shadow rollout. No CAN configuration or command API."""

import json
import threading
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from queue import Empty, Full, Queue
from typing import TYPE_CHECKING, Any

from lerobot.common.piper import ACTION_JOINT, ACTION_NAMES, STATE_NAMES

from ..config import RobotConfig
from ..robot import Robot
from .protection import PiperSDKLimits

if TYPE_CHECKING:
    from lerobot.cameras.realsense.rgbd_stream import HostClock
    from lerobot.processor.piper_geometry.observation import Observation


def _warmup_rgbd(pipe: Any) -> tuple["HostClock", int]:
    """Require a sustained stream of fresh, advancing RGB-D pairs before opening CAN."""
    from lerobot.cameras.realsense.rgbd_stream import HostClock, frameset

    clock = HostClock.now()
    deadline = clock.mono_ns + 10_000_000_000
    count = streak = 0
    previous = None
    reason = "waiting for D435i timestamps to settle"
    while True:
        frames = pipe.wait_for_frames(1000)
        received = HostClock.now()
        count += 1
        if received.mono_ns >= deadline:
            raise TimeoutError(f"D435i warmup timed out after {count} pairs: {reason}")
        # Global time fluctuates during startup. Discard two seconds at the
        # configured 30 Hz, then validate a full second using the live checks.
        if count <= 60:
            clock = received
            continue
        try:
            meta = frameset(frames, clock, received).metadata
            if not -10_000_000 <= received.wall_ns - meta["color_source_ns"] <= 200_000_000:
                raise ValueError("stale RGB frame")
            keys = ("color_frame", "depth_frame", "color_source_ns", "depth_source_ns")
            if previous is not None and any(meta[k] <= previous[k] for k in keys):
                raise ValueError("repeated or regressing RGB-D pair")
        except ValueError as exc:
            reason = str(exc)
            streak = 0
            previous = None
            clock = received
            continue
        previous = meta
        streak += 1
        if streak == 30:
            return received, count


@RobotConfig.register_subclass("piper_observer")
@dataclass(kw_only=True)
class PiperObserverConfig(RobotConfig):
    interface: str = "can0"
    workspace: Path = Path("data/runs/v03/workspace.json")
    output: Path = Path("data/inference")
    single_arm: bool = False


class PiperObserver(Robot):
    name = "piper_observer"
    log_prefix = "shadow"
    config_class = PiperObserverConfig

    def __init__(self, config: PiperObserverConfig):
        super().__init__(config)
        self.config = config
        self._resources = None
        self.sample = None
        self.latest = None
        self.gpu_geometry = None
        self.root = config.output / datetime.now().strftime(f"{self.log_prefix}_%Y%m%d_%H%M%S_%f")
        self._pending = Queue(maxsize=1)
        self._stop = threading.Event()
        self._failure = None
        self.overwritten = 0

    @property
    def observation_features(self) -> dict:
        return dict.fromkeys(STATE_NAMES, float)

    @property
    def action_features(self) -> dict:
        # Output order for prediction diagnostics only.
        return dict.fromkeys(ACTION_NAMES[ACTION_JOINT], float)

    @property
    def is_connected(self) -> bool:
        return self._resources is not None

    @property
    def is_calibrated(self) -> bool:
        return self.is_connected

    def configure(self) -> None:
        pass

    def calibrate(self) -> None:
        raise PermissionError("use an existing PiPER workspace")

    def send_action(self, action: dict) -> dict:
        raise PermissionError("piper_observer has no actuator transport")

    def _open_bus(self, offset: int):
        from lerobot.scripts.piper_record import PassiveLog

        return PassiveLog(self.root, self.config.interface, offset, single_arm=self.config.single_arm)

    def connect(self, calibrate: bool = False) -> None:
        from calibration.d435i import camera

        from lerobot.scripts.piper_monitor import _link

        if self.is_connected:
            raise RuntimeError("observer already connected")
        cfg = self.config
        self.sdk_limits = PiperSDKLimits()
        _link(cfg.interface, single_arm=cfg.single_arm)
        self.root.mkdir(parents=True, exist_ok=False)
        self._stop.clear()
        self._failure = None
        with ExitStack() as resources:
            pipe, meta = resources.enter_context(camera(self.workspace.camera["serial"]))
            if meta != self.workspace.camera:
                raise ValueError("D435i serial or calibration differs from training")
            clock, warmup_pairs = _warmup_rgbd(pipe)
            self.bus = resources.enter_context(self._open_bus(clock.offset))
            (self.root / "clock.json").write_text(
                json.dumps({"offset_ns": clock.offset, "warmup_pairs": warmup_pairs})
            )
            worker = threading.Thread(target=self._read, args=(pipe, clock), name="piper-rgbd", daemon=True)
            worker.start()
            resources.callback(self._stop_reader, worker)
            self._resources = resources.pop_all()

    def _stop_reader(self, worker: threading.Thread) -> None:
        self._stop.set()
        worker.join(timeout=3)
        if worker.is_alive():
            raise RuntimeError("D435i reader failed to stop")

    def _publish(self, packet: "Observation") -> None:
        self.latest = packet  # The UI can display fresh frames while the control worker homes.
        try:
            self._pending.put_nowait(packet)
        except Full:
            try:
                self._pending.get_nowait()
                self.overwritten += 1
            except Empty:
                pass  # Consumer took the previous packet after put_nowait.
            self._pending.put_nowait(packet)

    def _read(self, pipe, clock) -> None:
        from lerobot.cameras.realsense.rgbd_stream import HostClock, Sampler, frameset
        from lerobot.processor.piper_geometry.observation import build_observation

        sampler = Sampler()
        try:
            while not self._stop.is_set():
                frames = pipe.wait_for_frames(1000)
                capture = frameset(frames, clock, HostClock.now())
                feedback = self.bus.snapshot()
                for planned, item in sampler.push(capture):
                    obs = build_observation(
                        planned, item, feedback, self.workspace, self.tolerance_ms, self.gpu_geometry
                    )
                    self._publish(obs)
        except Exception as exc:
            self._failure = exc

    def get_observation(self) -> dict:
        if not self.is_connected:
            raise RuntimeError("observer disconnected")
        try:
            packet = self._pending.get(timeout=2)
        except Empty as exc:
            raise RuntimeError("D435i/P02 stream unavailable") from self._failure or exc
        if self._failure:
            raise RuntimeError("D435i/P02 stream failed") from self._failure
        self.sample = packet
        if self.sample.state is None:
            return {}
        return dict(zip(STATE_NAMES, self.sample.state.tolist(), strict=True))

    def disconnect(self) -> None:
        if self._resources is not None:
            resources, self._resources = self._resources, None
            resources.close()
