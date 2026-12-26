"""Live FlowDP3 execution. Only this strategy commits aligned RTC steps to P02."""

import json
import math
import time
from collections.abc import Callable
from pathlib import Path

from lerobot.common.piper import ACTION_JOINT, ACTION_NAMES, STATE_NAMES
from lerobot.datasets.piper.synchronizer import PERIOD
from lerobot.inference import PiperRTCInferenceEngine, RTCInferenceConfig
from lerobot.processor.piper_geometry.calibration import Workspace
from lerobot.robots.piper import PiperFollower, PiperFollowerConfig

from ..configs import PiperStrategyConfig, RolloutConfig
from ..context import RolloutContext
from .core import send_next_action
from .piper_shadow import PiperShadowStrategy, validate_policy


def validate_execution(cfg: RolloutConfig) -> tuple[Workspace, float]:
    """Reject incompatible pairs and incomplete model exports before opening any device."""
    if type(cfg.robot) is not PiperFollowerConfig or type(cfg.strategy) is not PiperStrategyConfig:
        raise ValueError("piper_follower and piper strategy must be used together")
    cfg.robot.require_motion()
    if not cfg.interactive or not isinstance(cfg.inference, RTCInferenceConfig):
        raise ValueError("P02 requires interactive start and guided RTC")
    if cfg.robot.gripper_effort is None:
        raise ValueError("set gripper_effort explicitly for PiPER execution")
    workspace, tolerance = validate_policy(cfg)
    folder = Path(cfg.policy.pretrained_path)
    record = folder / "evaluation.json"
    if folder.name == "last_ema" and not record.is_file():
        raise FileNotFoundError("last_ema requires val/action_mse for the saved step in metrics.jsonl")
    evaluation = json.loads(record.read_text())
    if not (
        type(evaluation.get("step")) is int
        and evaluation["step"] > 0
        and type(evaluation.get("val/action_mse")) in (float, int)
        and 0 <= evaluation.get("val/action_mse", math.nan) < math.inf
    ):
        raise ValueError("expected a validated FlowDP3 EMA export")
    if folder.name == "last_ema":
        source = json.loads((folder / "source.json").read_text())
        if source.get("step") != evaluation["step"]:
            raise ValueError("last_ema validation step differs from the exported EMA step")
    return workspace, tolerance


class PiperStrategy(PiperShadowStrategy):
    """Share the camera slot loop, warmup and diagnostics with the read-only observer."""

    execution = True
    on_preflight: Callable[[], None] | None = None
    before_control: Callable[[], bool] | None = None
    finishing_trial: Callable[[], bool] | None = None

    def wait_for_observation(self, ctx: RolloutContext) -> None:
        """Require a new camera and arm sample after warmup or operator input."""
        robot = ctx.hardware.robot_wrapper.inner
        start = time.monotonic_ns()
        while True:
            if ctx.runtime.shutdown_event.is_set():
                return
            ctx.hardware.robot_wrapper.get_observation()
            if self.on_preflight is not None and robot.sample.metrics["planned_ns"] >= start:
                self.on_preflight()
            if self.preview:
                self.preview.poll()
            sample = robot.sample
            now = time.monotonic_ns()
            if now - start >= 2_000_000_000:
                error = sample.metrics.get("error", "stale observation")
                raise RuntimeError(f"no fresh observation before enabling P02: {error}")
            depth_ns = sample.metrics.get("depth_ns", 0)
            if (
                sample.state is not None
                and sample.vectors is not None
                and start <= depth_ns <= now < depth_ns + PERIOD
            ):
                return

    def run(self, ctx: RolloutContext) -> None:
        robot = ctx.hardware.robot_wrapper.inner
        engine = self._require_engine()
        if not isinstance(robot, PiperFollower) or not isinstance(engine, PiperRTCInferenceEngine):
            raise TypeError("expected P02 follower and PiPER RTC engine")
        self.wait_for_observation(ctx)
        if ctx.runtime.shutdown_event.is_set():
            return
        # Opening the writer and obtaining fresh RGB-D may have taken time after Space.
        if self.before_control is not None and not self.before_control():
            return
        self._run_policy(ctx)

    def _run_policy(self, ctx: RolloutContext) -> None:
        robot = ctx.hardware.robot_wrapper.inner
        engine = self._require_engine()
        # Never reuse a pre-home observation for the first RTC step.
        with robot.control(
            lambda: ctx.runtime.shutdown_event.is_set() or engine.failed,
            finish_current=self.finishing_trial,
        ):
            super().run(ctx)

    def _dispatch(self, ctx: RolloutContext, row: dict) -> None:
        if ctx.runtime.shutdown_event.is_set():
            return
        wrapper = ctx.hardware.robot_wrapper
        robot = wrapper.inner
        obs = dict(zip(STATE_NAMES, row["state"], strict=True))
        if send_next_action(obs, obs, ctx, self._require_interpolator()) is None:
            raise RuntimeError("RTC denied P02 dispatch")
        row["dispatch_allowed"] = True
        # First fresh feedback after submission measures early response, not final convergence.
        end = time.monotonic() + 0.1
        while time.monotonic() < end:
            if ctx.runtime.shutdown_event.is_set():
                return
            latest = robot.bus.snapshot()[-1]
            if latest.ns > row["sent_ns"] and not latest.reason:
                measured = dict(
                    zip(ACTION_NAMES[ACTION_JOINT], [*latest.q.tolist(), latest.width], strict=True)
                )
                row.update(
                    response_ns=latest.ns,
                    feedback_action=measured,
                    tracking_error={k: measured[k] - v for k, v in row["sent_action"].items()},
                )
                return
            time.sleep(0.001)
        raise TimeoutError("no fresh P02 response after command")
