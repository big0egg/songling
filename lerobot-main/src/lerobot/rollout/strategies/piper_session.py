"""Interactive P02 lifecycle. Tk stays on the caller thread. One worker owns control segments."""

from __future__ import annotations

import json
import logging
import time
import traceback
from collections import Counter
from collections.abc import Callable
from enum import StrEnum
from threading import Thread
from typing import TYPE_CHECKING

import numpy as np

from lerobot.datasets.piper import load_task
from lerobot.robots.piper import MotionCancelledError, MotionLockedError

from ..controller import RolloutController, RolloutEvent
from .piper_recorder import PiperRecorder

if TYPE_CHECKING:
    from lerobot.processor.piper_geometry.observation import Observation

    from ..context import RolloutContext
    from .piper import PiperStrategy


class Phase(StrEnum):
    STARTUP = "startup"
    READY = "ready"
    RUNNING = "running"
    PAUSING = "pausing"
    PAUSED = "paused"
    ENDING = "ending"
    REVIEW = "review"
    REVIEW_SETTLING = "review_settling"
    HOMING = "homing"
    STOPPING_HOME = "stopping_home"
    HOME_PAUSED = "home_paused"
    HOME_SETTLING = "home_settling"
    HOME_REQUIRED = "home_required"
    SAVING = "saving"
    LOCKED = "locked"
    EXIT = "exit"
    FAULT = "fault"


_HOME_PHASES = (Phase.STARTUP, Phase.HOMING)
logger = logging.getLogger(__name__)


class PiperSession(RolloutController):
    """Use the LeRobot linked segment stop and runtime, with explicit, nonqueued operator intent."""

    def __init__(
        self,
        strategy: PiperStrategy,
        ctx: RolloutContext,
        on_event: Callable | None = None,
        report: Callable[[str], None] | None = None,
    ):
        super().__init__(strategy, ctx, on_event)
        self.robot = ctx.hardware.robot_wrapper.inner
        self.robot.prepare_interaction()
        self.preview = strategy.preview
        self.report = report
        self.phase = Phase.STARTUP if self.robot.config.home_on_start else Phase.READY
        self.focused = self.preview is None
        self.message = ""
        self.lock_reason = ""
        self.recorder: PiperRecorder | None = None
        self.episode = False
        self._start_pending = False
        self._after_home = False
        self.pauses = 0
        self.started = 0.0
        self.results: Counter[str] = Counter()
        self._result = None
        self._end_requested_ns = 0
        self._review_phase: Phase | None = None
        self._segment_stop.set()
        self._strategy.log.on_row = self._record_step
        self._strategy.on_preflight = self._record_preflight
        self._strategy.finishing_trial = self._finishing_trial

    def _open_writer(self) -> None:
        cfg = self._ctx.runtime.cfg
        if self._strategy.config.save_episode:
            task, _ = load_task(self._strategy.config.task_id)
            ws = self.robot.workspace
            self.recorder = PiperRecorder(
                self.robot.config.output / task.directory,
                {
                    "task_id": task.task_id,
                    "task": task.name,
                    "policy": cfg.policy.type,
                    "checkpoint": str(cfg.policy.pretrained_path),
                    "n_obs_steps": cfg.policy.n_obs_steps,
                    "sa_centers": self._ctx.policy.policy.cloud_encoder.num_centers,
                    "fps": cfg.fps,
                    "inference": "guided_rtc",
                    "calibration_id": ws.profile["calibration_id"],
                    "depth_scale_m": ws.camera["depth_scale_m"],
                },
                self._strategy.config.save_queue_capacity,
            )

    def _record_step(self, row: dict) -> None:
        if self.recorder is not None:
            sample = self.robot.sample
            if sample.metrics is not row:
                raise RuntimeError("PiPER observation and dispatch slot differ")
            self.recorder.capture(sample, "running")

    def _record_preflight(self) -> None:
        self._record_observation(self.robot.sample, "preparing")

    def _record_observation(self, sample: Observation | None, phase: str) -> None:
        rec = self.recorder
        # A packet seen through latest while settling may still be in the single-slot
        # camera queue when the regular observer resumes.
        if (
            rec is not None
            and rec.active
            and sample is not None
            and (rec.last_ns is None or sample.metrics["planned_ns"] > rec.last_ns)
        ):
            rec.capture(sample, phase)

    def _finish(self, outcome: str) -> None:
        if not self.episode:
            return
        if self.recorder is not None:
            self.recorder.end(outcome, self.pauses, lock_reason=self.lock_reason)
        self.results[outcome] += 1
        self.episode = False
        self._start_pending = False

    def _motion_event(self, event: str, phase: Phase, reason: str = "") -> None:
        """Persist sparse session events even after the trial has already been labelled."""
        robot = self.robot
        cfg = robot.config
        try:
            if not robot.root.is_dir():
                return
            row = {
                "time_ns": time.time_ns(),
                "monotonic_ns": time.monotonic_ns(),
                "event": event,
                "phase": phase.value,
                "reason": reason,
                "last_episode": self.recorder.name if self.recorder is not None else "",
                "home_joint_deg": cfg.home_joint_deg,
                "home_gripper_mm": cfg.home_gripper_width_mm,
                "home_progress_ns": robot.home_progress_ns.copy(),
            }
            try:
                status, enabled, arrived, lost = robot.bus.review_status()
                row.update(
                    status_2a1=status.hex(), enabled=enabled, arrived_since_ns=arrived, control_lost_ns=lost
                )
                sample = robot.bus.snapshot()[-1]
                if sample.reason or sample.q is None or sample.dq is None:
                    raise ValueError(sample.reason or "incomplete motion feedback")
                if not np.isfinite([*sample.q, *sample.dq, sample.width]).all():
                    raise ValueError("nonfinite motion feedback")
                row.update(
                    feedback_ns=sample.ns,
                    joints_deg=np.rad2deg(sample.q).tolist(),
                    speed_rad_s=sample.dq.tolist(),
                    gripper_mm=sample.width * 1000,
                )
            except (RuntimeError, ValueError) as exc:
                row["feedback_error"] = str(exc)
            with (robot.root / "motion.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        except (OSError, TypeError, ValueError):
            logger.exception("Could not record P02 motion event %s (%s)", event, reason)

    def _fault(self, reason: str) -> None:
        with self._control_lock:
            previous = self.phase
            self.phase = Phase.FAULT
            self._segment_stop.set()
            self._stop_requested.set()
            self._strategy_failure_traceback = self._strategy_failure_traceback or reason
        try:
            self.robot.request_pause()
        except Exception:
            self._strategy_failure_traceback += "\n" + traceback.format_exc()
        if previous != Phase.FAULT:
            self._motion_event("fault", previous, reason)

    def _revoke(self, target: Phase) -> None:
        # Called with _control_lock held. The CAN lock covers at most one in-flight
        # packet. The urgent path has no dependency on model, UI refresh or writer.
        self._segment_stop.set()
        self.phase = target
        try:
            self.robot.request_pause()
        except Exception:
            self.phase = Phase.FAULT
            self._strategy_failure_traceback = traceback.format_exc()
            self._stop_requested.set()

    def _finishing_trial(self) -> bool:
        # Also read inside the driver's TX lock. Never acquire _control_lock here.
        return (
            self.phase == Phase.ENDING
            and not self._global_shutdown.is_set()
            and not self._stop_requested.is_set()
            and not self.failed
        )

    def command(self, name: str) -> bool:
        """Apply only to the present state. Never enqueue a deferred start, resume or home."""
        with self._control_lock:
            state = self.phase
            if name in ("focus", "blur"):
                self.focused = name == "focus"
                if self.focused or not self._strategy.config.pause_on_focus_loss:
                    return True
                name = "pause"
            if self.stopped or state in (Phase.FAULT, Phase.EXIT):
                return False
            if state == Phase.LOCKED:
                if name != "stop":
                    return False
                self._stop_requested.set()
                return True
            if state == Phase.HOME_REQUIRED and name not in ("stop", "reset"):
                return False
            if state in (Phase.HOME_SETTLING, Phase.REVIEW_SETTLING) and name != "stop":
                return False
            self.message = ""
            if name == "stop":
                self._stop_requested.set()
                self._revoke(Phase.EXIT)
                return True
            if self.failed or self._global_shutdown.is_set() or self._stop_requested.is_set():
                return False
            if name == "space":
                name = "start" if state == Phase.READY else "end"
            if name == "toggle":
                name = "resume" if state == Phase.PAUSED else "pause"
            if name == "pause" and state in (Phase.RUNNING, Phase.ENDING, *_HOME_PHASES):
                self._revoke(Phase.STOPPING_HOME if state in _HOME_PHASES else Phase.PAUSING)
            elif name == "end" and state in (Phase.RUNNING, Phase.PAUSED):
                # Stop the RTC segment, leaving the controller's last goal intact.
                self._end_requested_ns = time.monotonic_ns()
                self.phase = Phase.ENDING
                self._segment_stop.set()
            elif name in ("success", "failure") and state == Phase.REVIEW:
                self._result = name
                self.phase = Phase.SAVING
            elif (
                (name == "start" and state == Phase.READY)
                or (name == "resume" and state == Phase.PAUSED)
                or (
                    name == "reset"
                    and state
                    in (Phase.READY, Phase.REVIEW, Phase.PAUSED, Phase.HOME_PAUSED, Phase.HOME_REQUIRED)
                )
            ):
                if not self.focused and self._strategy.config.pause_on_focus_loss:
                    self.message = "Click the preview to focus"
                    return False
                if name == "reset" and self.robot.config.home_joint_deg is None:
                    self.message = "R unavailable: configure home pose and opening"
                    return False
                self.phase = Phase.HOMING if name == "reset" else Phase.RUNNING
                self._segment_stop.clear()
            else:
                return False
            return True

    def start(self) -> bool:
        return self.command("start")

    def reset(self) -> bool:
        return self.command("reset")

    def stop(self) -> None:
        self.command("stop")

    def _transition(self, expected: Phase, target: Phase) -> None:
        with self._control_lock:
            if self.phase == expected:
                self._segment_stop.set()
                self.phase = target

    def _prepare_home(self, phase: Phase) -> None:
        """Move to configured joints and opening before READY. RTC and recording stay idle."""
        self._finish("aborted")
        if self._segment_stop.is_set():
            return
        self._after_home = False
        self._running.set()
        try:
            self.robot.home_progress_ns.clear()
            self._motion_event("home_requested", phase)
            # Idle means that the previous motion ended. The current pose may differ from home.
            self.robot.check_idle()
            if phase == Phase.STARTUP:
                self._strategy.wait_for_observation(self._ctx)
            if self._segment_stop.is_set():
                self._motion_event("home_cancelled", phase)
                return
            self.robot.home(lambda: self._segment_stop.is_set() or self.failed)
            self._after_home = True
            self._transition(phase, Phase.READY)
            self._motion_event("home_confirmed", phase)
        except MotionCancelledError:
            if not self._segment_stop.is_set():
                raise
            self._motion_event("home_cancelled", phase)
        finally:
            self._running.clear()

    def _home_ready(self, expected: Phase) -> bool:
        """Latch position drift. Recheck arrival or a speed excursion without issuing a target."""
        settling = expected == Phase.HOME_SETTLING
        check = self.robot.home_readiness(settling=settling)
        with self._control_lock:
            if self.phase != expected or self._stop_requested.is_set() or self._global_shutdown.is_set():
                return False
            if check.deviation is None and check.settling is None:
                if not settling:
                    return True
                # Never replay a Space pressed before or during the wait.
                self.phase = Phase.READY
                self.message = "Stationary. Press Space to start."
            else:
                self._segment_stop.set()
                if check.deviation is not None:
                    self._after_home = False
                    self.phase = Phase.HOME_REQUIRED
                    self.message = f"{check.deviation}. Check the area and press R to home."
                else:
                    self._after_home = True
                    self.phase = Phase.HOME_SETTLING
                    self.message = f"Waiting for 200 ms of stationary feedback. {check.settling}"
            target = self.phase
        if target != expected:
            self._motion_event(target.value, expected, check.deviation or check.settling or "")
        if target == Phase.READY:
            return True
        # A late deviation can occur after the writer began but before policy control.
        self._finish("aborted")
        return False

    def _admit_first_control(self) -> bool:
        # A pause while waiting for fresh RGB-D leaves the first start pending.
        # Once admitted, a normal resume can continue away from the home pose.
        if not self._home_ready(Phase.RUNNING):
            return False
        self._start_pending = False
        return True

    def _run_motion(self, phase: Phase) -> None:
        if not self.episode:
            self._start_pending = self.robot.config.home_on_start or self._after_home
        if self._start_pending and not self._home_ready(phase):
            return
        self._after_home = False
        if not self.episode:
            if self.recorder is not None:
                self.recorder.begin()
            self.episode = True
            self.pauses = 0
            self.started = time.monotonic()
        if self._segment_stop.is_set():
            return
        self._running.set()
        try:
            if self._start_pending:
                self._strategy.before_control = self._admit_first_control
            previous = self.robot.sample
            self._strategy.run(self._ctx)
            if self._segment_stop.is_set():
                # Preserve a slot consumed during cancellation, but never an idle
                # sample or a newer packet still in the camera queue.
                if self.robot.sample is not previous:
                    self._record_observation(
                        self.robot.sample, "ending" if self._finishing_trial() else "stopping"
                    )
            else:
                self.command("end")  # An explicit finite duration uses the same stop protocol.
        except MotionCancelledError:
            if not self._segment_stop.is_set():
                raise
        finally:
            self._strategy.before_control = None
            self._running.clear()

    def _settle(self, phase: Phase) -> None:
        def record_feedback() -> None:
            self._record_observation(self.robot.latest, "ending" if phase == Phase.ENDING else "stopping")

        self._ctx.policy.inference.pause()
        self._strategy.reset_control_state()
        if phase == Phase.ENDING:
            if not self.robot.confirm_end(self._end_requested_ns, self._finishing_trial, record_feedback):
                return  # An urgent request took over. Its own stop must be confirmed separately.
        else:
            self.robot.confirm_pause(record_feedback)
        if phase == Phase.STOPPING_HOME:
            target = Phase.HOME_PAUSED
        elif not self.episode:
            target = Phase.READY
        elif phase == Phase.ENDING:
            self.robot.begin_review()
            self._review_phase = Phase.REVIEW
            target = Phase.REVIEW
        else:
            self.pauses += 1
            target = Phase.PAUSED
        self._transition(phase, target)

    def _review_ready(self, phase: Phase) -> bool:
        """Discard a motion request if arrival changed since the last idle tick."""
        ready = self.robot.review_ready()
        with self._control_lock:
            if self.phase != phase or self._stop_requested.is_set() or self._global_shutdown.is_set():
                return False
            if not ready:
                self._segment_stop.set()
                self.phase = Phase.REVIEW_SETTLING
                self.message = "Rechecking arrival and standstill. No motion requests are queued."
                return False
            if phase == Phase.REVIEW_SETTLING:
                assert self._review_phase is not None
                self.phase = self._review_phase
                self.message = ""
            elif phase in (Phase.RUNNING, Phase.HOMING):
                self._review_phase = None
            return True

    def _lock_motion(self, reason: str) -> None:
        """Finish the trial and keep observation alive. No transition back to motion."""
        with self._control_lock:
            previous = self.phase
            self._segment_stop.set()
            self.lock_reason = self.message = reason
            self.phase = Phase.LOCKED
        # A home timeout may have a pending target. A pause already submitted
        # its stop request, so request_pause() will not submit it a second time.
        try:
            self.robot.request_pause()
            self._ctx.policy.inference.pause()
            self._strategy.reset_control_state()
        finally:
            logger.error("P02 LOCKED in %s: %s", previous.value, reason)
            self._motion_event("locked", previous, reason)
        self._finish("fault")

    def _step(self, phase: Phase) -> None:
        # Recheck before closing an unlabelled trial or granting a new control segment.
        if (
            self._review_phase is not None
            and phase in (Phase.RUNNING, Phase.HOMING)
            and not self._review_ready(phase)
        ):
            return
        # A repeated R can race the first idle tick after a successful home.
        if phase == Phase.HOMING and self._after_home and not self._home_ready(phase):
            return
        if phase in _HOME_PHASES:
            self._prepare_home(phase)
        elif phase == Phase.RUNNING:
            self._run_motion(phase)
        elif phase in (Phase.PAUSING, Phase.STOPPING_HOME, Phase.ENDING):
            self._settle(phase)
        elif phase == Phase.SAVING:
            self._finish(self._result)
            self._result = None
            self._review_phase = Phase.HOME_REQUIRED if self.robot.config.home_on_start else Phase.READY
            self._transition(phase, self._review_phase)
        else:
            self._strategy.on_idle(self._ctx)
            if phase == Phase.LOCKED:
                self.message = f"{self.lock_reason} | {self.robot.monitor_status()}"
                return
            if phase in (self._review_phase, Phase.REVIEW_SETTLING):
                self._review_ready(phase)
                return
            if phase in (Phase.READY, Phase.HOME_SETTLING) and (
                self.robot.config.home_on_start or self._after_home
            ):
                self._home_ready(phase)
                return
            self.robot.check_idle()
            if phase == Phase.PAUSED:
                self._record_observation(self.robot.sample, "paused")

    def _work(self) -> None:
        try:
            while not self._stop_requested.is_set() and not self._global_shutdown.is_set():
                if self.failed:
                    raise RuntimeError(self.failure_traceback or "RTC failed")
                if self.recorder is not None:
                    self.recorder.check()
                try:
                    self._step(self.phase)
                except MotionLockedError as exc:
                    self._lock_motion(str(exc))
        except Exception:
            self._fault(traceback.format_exc())
        finally:
            try:
                self._segment_stop.set()
                if not self.lock_reason:
                    self.robot.confirm_pause()
            except Exception:
                self._fault(traceback.format_exc())
            try:
                self._finish("fault" if self.failed else self._result or "aborted")
            except Exception:
                self._fault(traceback.format_exc())
            self._stopped.set()

    def _prepare_startup(self) -> None:
        if self.phase != Phase.STARTUP:
            return
        if self.preview is not None:
            # Drain pending focus, pause and quit events after recorder setup.
            self.preview.refresh(self)
        with self._control_lock:
            if self.phase != Phase.STARTUP:
                return
            if not self.focused and self._strategy.config.pause_on_focus_loss:
                self.phase = Phase.HOME_PAUSED
                self.message = "Startup home paused. Focus the preview and press R to home."
                return
            self._segment_stop.clear()

    def serve(self) -> None:
        if self.stopped:
            raise RuntimeError("PiPER session already finished")
        self._open_writer()
        worker = Thread(target=self._work, name="piper-control")
        reported = None
        try:
            self._prepare_startup()
            worker.start()
            while not self._stopped.wait(0.005):
                if self._global_shutdown.is_set():
                    self.stop()
                if self._ctx.policy.inference.failed or self.robot.bus.failure or self.robot._failure:
                    raise RuntimeError(self.failure_traceback or "P02 camera or CAN failure")
                if self.preview is not None:
                    self.preview.refresh(self)
                elif self.report and self.phase != reported:
                    reported = self.phase
                    self.report(f"P02 {reported.value} {self.message}".rstrip())
        except Exception:
            self._fault(traceback.format_exc())
        finally:
            self.stop()
            if worker.ident is not None:
                worker.join()
            else:
                self._stopped.set()
            if self.recorder is not None:
                try:
                    self.recorder.close()
                except Exception:
                    self._fault(traceback.format_exc())
            if self.failed:
                self._emit(RolloutEvent.STRATEGY_FAILED)
