"""Opt-in P02 startup and R homing probe. No policy or recorded trajectory is sent.

Use the production interactive session with frame 12 as the temporary joint
home. Physical movement is possible BEFORE Space, only after local confirmation.
Space exercises inference on new live inputs with the test model isolated.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import yaml
from lerobot.robots.piper import PiperFollower, PiperFollowerConfig
from lerobot.robots.piper.follower import HomeReadiness
from lerobot.rollout import InteractiveSession, LinkedEvent
from lerobot.rollout.context import RolloutContext
from lerobot.rollout.strategies.piper import PiperStrategy
from lerobot.rollout.strategies.piper_shadow import PiperShadowStrategy
from piper_interaction_probe import (
    _FRAME_12_MDEG,
    KEYS,
    fixture_inputs,
    make_context,
    mark_preview,
    prewarm_archive,
    selected,
)

EXECUTION_CONFIG = Path("configs/inference/piper_flowdp3_execute.yaml")
WAIT_NS = 2_000_000_000


def frame_12_home(rows: list[dict]) -> list[float]:
    """Read the original demonstrated target, never the measured arm state."""
    ((_, action),) = selected(rows, 12, 1)
    angles = np.rad2deg([action[name] for name in KEYS[:6]])
    if tuple(np.rint(angles * 1000)) != _FRAME_12_MDEG:
        raise ValueError("unexpected frame 12 joint target")
    return angles.round(3).tolist()


class StartupFollower(PiperFollower):
    """Allow only the reviewed home via the normal driver, including its stop path."""

    log_prefix = "startup_probe"

    def __init__(self, config: PiperFollowerConfig):
        super().__init__(config)
        self.origin: np.ndarray | None = None
        self.completed_homes = 0
        self.home_attempts = 0
        self.readiness_events: list[dict] = []

    def home_readiness(self, *, settling: bool) -> HomeReadiness:
        check = super().home_readiness(settling=settling)
        state = (
            "required" if check.deviation else "settling" if check.settling else "ready"
        )
        if not self.readiness_events or self.readiness_events[-1]["state"] != state:
            self.readiness_events.append(
                {
                    "ns": time.time_ns(),
                    "state": state,
                    "reason": check.deviation or check.settling,
                    "completed_homes": self.completed_homes,
                }
            )
            print("Home readiness", state, check.deviation or check.settling or "")
        return check

    def _stationary_pose(self) -> np.ndarray:
        start = time.monotonic_ns()
        deadline = start + WAIT_NS
        reason = "no fresh feedback"
        while time.monotonic_ns() < deadline:
            if self._homing:
                self._check()  # P, loss of focus and quit revoke the pending request.
            self._check_idle_status(*self.bus.status())
            pose, reason = self.stationary_window(self.bus.snapshot(), start)
            if pose is not None:
                if self._homing:
                    self._check()
                self._check_idle_status(*self.bus.status())
                now = time.monotonic_ns()
                if now >= deadline:
                    reason = "feedback arrived after deadline"
                    break
                print(f"P02 stationary for 200 ms, waited {(now - start) / 1e6:.0f} ms")
                return pose
            time.sleep(0.005)
        if self._homing:
            self._check()
        # The session keeps monitoring feedback in LOCKED, without granting motion.
        self._lock_motion(f"P02 stationary check timed out after 2 s: {reason}")

    def confirm_site(self) -> None:
        if not sys.stdin.isatty():
            raise PermissionError("local operator confirmation required")
        angles, width = self._home_target()
        origin = self._stationary_pose()
        print("P02 physical motion before Space. Current joints (deg)", origin)
        print("Frame 12 home (deg)", np.rad2deg(angles))
        print("Change (deg)", np.rad2deg(angles) - origin)
        print(
            "Opening (mm)",
            width * 1000,
            "effort (SDK units)",
            self.config.gripper_effort,
        )
        print("Startup and R can move the arm. Space runs predictions only.")
        answer = input(
            "Confirm isolated unloaded P02, clear path and support, nobody in reach, "
            "independent stop and recovery ready. Type P02 STARTUP HOME 12 to authorize: "
        )
        if answer != "P02 STARTUP HOME 12":
            raise PermissionError("startup motion not confirmed")
        self.origin = origin

    def configure(self) -> None:
        if not self._homing or self.origin is None:
            raise PermissionError("only confirmed homing is permitted")
        angles, _ = self._home_target()
        goal = np.rad2deg(angles)
        if tuple(np.rint(goal * 1000)) != _FRAME_12_MDEG:
            raise PermissionError("home target changed")
        current = self._stationary_pose()
        # Check the actual origin shown to the operator, not distance to the
        # destination. A cancelled home may be partway through the same move.
        if not self.home_attempts:
            if np.max(np.abs(current - self.origin)) > 0.5:
                raise PermissionError("start pose changed after confirmation")
        elif np.any(current < np.minimum(self.origin, goal) - 1) or np.any(
            current > np.maximum(self.origin, goal) + 1
        ):
            raise PermissionError("outside the confirmed start and home range")
        self.home_attempts += 1
        super().configure()

    def home(self, cancelled: Callable[[], bool]) -> None:
        super().home(cancelled)
        self.completed_homes += 1

    def send_action(self, action: dict[str, float]) -> dict[str, float]:
        raise PermissionError("startup probe blocks policy actions")


class StartupStrategy(PiperStrategy):
    """Use the formal preflight, then predict without opening a policy control segment."""

    def _run_policy(self, ctx: RolloutContext) -> None:
        PiperShadowStrategy.run(self, ctx)

    def _dispatch(self, ctx: RolloutContext, row: dict) -> None:
        row["dispatch_allowed"] = False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--home-effort", type=int, required=True)
    args = parser.parse_args()
    if not sys.stdin.isatty() or not torch.cuda.is_available():
        raise RuntimeError("requires an on-site terminal and CUDA")
    _, ws, rows = fixture_inputs()
    settings = yaml.safe_load(EXECUTION_CONFIG.read_text())["robot"]
    if (
        settings["home_on_start"] is not True
        or settings["home_gripper_width_mm"] != 5
        or settings["home_speed_percent"] != 10
    ):
        raise ValueError("review the changed home settings before testing")
    robot = StartupFollower(
        PiperFollowerConfig(
            single_arm=True,
            allow_motion=args.live,
            output=Path("data/inference/probes/startup"),
            home_on_start=True,
            home_joint_deg=frame_12_home(rows),
            home_gripper_width_mm=settings["home_gripper_width_mm"],
            home_speed_percent=settings["home_speed_percent"],
            gripper_effort=args.home_effort,
        )
    )
    print(
        "P02 startup probe: live homing after operator confirmation. Model output blocked."
    )
    prewarm_archive(ws, rows)
    gc.collect()
    ctx = make_context(robot, rows, ws, False)
    ctx.runtime.shutdown_event = LinkedEvent(ctx.runtime.shutdown_event)
    cfg = ctx.runtime.cfg
    cfg.interactive = True
    cfg.duration = 0
    cfg.strategy.visualize = True
    cfg.strategy.pause_on_focus_loss = True
    strategy = StartupStrategy(cfg.strategy)
    strategy.preview = strategy.log = None
    robot.connect()
    try:
        ctx.hardware.robot_wrapper.get_observation()
        strategy.setup(ctx)
        robot.confirm_site()
        session = InteractiveSession(strategy, ctx)
        mark_preview(strategy.preview, "startup")
        # The focused preview is the only command source.
        session.controller.serve()
        if session.controller.failed or session.controller.lock_reason:
            raise RuntimeError(
                session.controller.lock_reason or session.controller.failure_traceback
            )
    finally:
        try:
            strategy.teardown(ctx)
        finally:
            report = {
                "test_only": True,
                "source_frame": 12,
                "policy_tx_allowed": False,
                "origin_deg": None if robot.origin is None else robot.origin.tolist(),
                "home_deg": robot.config.home_joint_deg,
                "home_width_mm": robot.config.home_gripper_width_mm,
                "home_attempts": robot.home_attempts,
                "completed_homes": robot.completed_homes,
                "readiness_events": robot.readiness_events,
                "link": robot.bus.counters,
            }
            (robot.root / "startup.json").write_text(
                json.dumps(report, indent=2, allow_nan=False)
            )


if __name__ == "__main__":
    main()
