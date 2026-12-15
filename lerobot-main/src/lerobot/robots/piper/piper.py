"""Read-only test robot. This module never imports a hardware SDK."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from lerobot.common.piper import ACTION_JOINT, ACTION_NAMES, STATE_NAMES, build_actions, build_state

from ..robot import Robot
from .config_piper import PiperConfig


@dataclass(frozen=True)
class PiperSample:
    feedback_ns: int
    target_ns: int
    state: np.ndarray
    labels: dict[str, np.ndarray]


class PiperMonitor(Protocol):
    """Receiver boundary. A future V3 monitor must not expose command methods."""

    def sample(self, timestamp_ns: int) -> PiperSample: ...


def mock_pose(q: np.ndarray) -> np.ndarray:
    """Synthetic fixture geometry only. It is deliberately not a PiPER kinematic model."""
    s, c = np.sin(q[5]), np.cos(q[5])
    return np.array([0.35 + 0.1 * q[0], 0.1 * q[1], 0.15 + 0.1 * q[2], c, s, 0, -s, c, 0], dtype=np.float32)


class Piper(Robot):
    name = "piper"
    config_class = PiperConfig

    def __init__(self, config: PiperConfig):
        super().__init__(config)
        self.config = config
        self._connected = False
        self._tick = 0

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return self._connected  # Synthetic coordinates only.

    @property
    def observation_features(self) -> dict:
        return dict.fromkeys(STATE_NAMES, float)

    @property
    def action_features(self) -> dict:
        return dict.fromkeys(ACTION_NAMES[ACTION_JOINT], float)

    def connect(self, calibrate: bool = True) -> None:
        if self.config.mode != "mock":
            raise RuntimeError("hardware connection is disabled")
        if self._connected:
            raise RuntimeError("already connected")
        self._tick = 0
        self._connected = True

    def configure(self) -> None:
        if self.config.mode != "mock":
            raise RuntimeError("hardware configuration is disabled")

    def calibrate(self) -> None:
        raise NotImplementedError("no hardware calibration in the synthetic driver")

    def disconnect(self) -> None:
        self._connected = False

    def sample(self, timestamp_ns: int) -> PiperSample:
        if not self.is_connected:
            raise RuntimeError("connect the mock robot first")
        t = timestamp_ns * 1e-9
        phase = t + np.arange(6)
        q = 0.2 * np.sin(phase)
        dq = 0.2 * np.cos(phase)
        width = 0.035 + 0.015 * np.cos(t)
        state = build_state(q, dq, mock_pose(q), width, 0.1 + 0.02 * np.sin(t))
        labels = build_actions(0.2 * np.sin(phase + 0.1), 0.035 + 0.015 * np.cos(t + 0.1), mock_pose)
        return PiperSample(timestamp_ns, timestamp_ns, state, labels)

    def get_observation(self) -> dict[str, float]:
        state = self.sample(self._tick * 100_000_000).state
        self._tick += 1
        return dict(zip(STATE_NAMES, state.tolist(), strict=True))

    def send_action(self, action: dict) -> dict:
        raise PermissionError("PiPER v0.1 is read-only. Commands are disabled in every mode.")
