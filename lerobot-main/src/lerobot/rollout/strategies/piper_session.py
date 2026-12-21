"""Interactive P02 lifecycle. Tk stays on the caller thread. One worker owns control segments."""

from __future__ import annotations

import time
import traceback
from collections import Counter
from collections.abc import Callable
from enum import StrEnum
from threading import Thread
from typing import TYPE_CHECKING

from lerobot.datasets.piper import load_task
from lerobot.robots.piper import MotionCancelledError

from ..controller import RolloutController, RolloutEvent
from .piper_recorder import PiperRecorder

if TYPE_CHECKING:
    from lerobot.processor.piper_geometry.observation import Observation

    from ..context import RolloutContext
    from .piper import PiperStrategy


class Phase(StrEnum):
    READY = "ready"
    RUNNING = "running"
    PAUSING = "pausing"
    PAUSED = "paused"
    ENDING = "ending"
    REVIEW = "review"
    HOMING = "homing"
    STOPPING_HOME = "stopping_home"
    HOME_PAUSED = "home_paused"
    SAVING = "saving"
    EXIT = "exit"
    FAULT = "fault"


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
        self.phase = Phase.READY
        self.focused = self.preview is None
        self.message = ""
        self.recorder: PiperRecorder | None = None
        self.episode = False
        self.pauses = 0
        self.started = 0.0
        self.results: Counter[str] = Counter()
        self._result = None
        self._segment_stop.set()
        self._strategy.log.on_row = self._record_step
        self._strategy.on_preflight = self._record_preflight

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
            self.recorder.end(outcome, self.pauses)
        self.results[outcome] += 1
        self.episode = False

    def _fault(self, reason: str) -> None:
        with self._control_lock:
            self.phase = Phase.FAULT
            self._segment_stop.set()
            self._stop_requested.set()
            self._strategy_failure_traceback = self._strategy_failure_traceback or reason
        try:
            self.robot.request_pause()
        except Exception:
            self._strategy_failure_traceback += "\n" + traceback.format_exc()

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
            if name == "pause" and state in (Phase.RUNNING, Phase.HOMING):
                self._revoke(Phase.PAUSING if state == Phase.RUNNING else Phase.STOPPING_HOME)
            elif name == "end" and state in (Phase.RUNNING, Phase.PAUSED):
                self._revoke(Phase.ENDING)
            elif name in ("success", "failure") and state == Phase.REVIEW:
                self._result = name
                self.phase = Phase.SAVING
            elif (
                (name == "start" and state == Phase.READY)
                or (name == "resume" and state == Phase.PAUSED)
                or (name == "reset" and state in (Phase.READY, Phase.REVIEW, Phase.PAUSED, Phase.HOME_PAUSED))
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

    def _run_motion(self, phase: Phase) -> None:
        if phase == Phase.HOMING:
            self._finish("aborted")
        elif not self.episode:
            if self.recorder is not None:
                self.recorder.begin()
            self.episode = True
            self.pauses = 0
            self.started = time.monotonic()
        if self._segment_stop.is_set():
            return
        self._running.set()
        try:
            if phase == Phase.HOMING:
                self.robot.home(lambda: self._segment_stop.is_set() or self.failed)
                self._transition(phase, Phase.READY)
            else:
                previous = self.robot.sample
                self._strategy.run(self._ctx)
                if self._segment_stop.is_set():
                    # A stop can arrive inside get_observation() or tick(). In that case
                    # _predict exits before log.write. Persist the consumed slot once,
                    # never an idle frame or a newer packet still in the camera queue.
                    if self.robot.sample is not previous:
                        self._record_observation(self.robot.sample, "stopping")
                else:
                    self.command("end")  # An explicit finite duration uses the same stop protocol.
        except MotionCancelledError:
            if not self._segment_stop.is_set():
                raise
        finally:
            self._running.clear()

    def _settle(self, phase: Phase) -> None:
        self.robot.confirm_pause(lambda: self._record_observation(self.robot.latest, "stopping"))
        self._ctx.policy.inference.pause()
        self._strategy.reset_control_state()
        if phase == Phase.STOPPING_HOME:
            target = Phase.HOME_PAUSED
        elif not self.episode:
            target = Phase.READY
        elif phase == Phase.ENDING:
            target = Phase.REVIEW
        else:
            self.pauses += 1
            target = Phase.PAUSED
        self._transition(phase, target)

    def _work(self) -> None:
        try:
            while not self._stop_requested.is_set() and not self._global_shutdown.is_set():
                if self.failed:
                    raise RuntimeError(self.failure_traceback or "RTC failed")
                if self.recorder is not None:
                    self.recorder.check()
                phase = self.phase
                if phase in (Phase.RUNNING, Phase.HOMING):
                    self._run_motion(phase)
                elif phase in (Phase.PAUSING, Phase.STOPPING_HOME, Phase.ENDING):
                    self._settle(phase)
                elif phase == Phase.SAVING:
                    self._finish(self._result)
                    self._result = None
                    self._transition(phase, Phase.READY)
                else:
                    self._strategy.on_idle(self._ctx)
                    self.robot.check_idle()
                    if phase == Phase.PAUSED:
                        self._record_observation(self.robot.sample, "paused")
        except Exception:
            self._fault(traceback.format_exc())
        finally:
            try:
                self._segment_stop.set()
                self.robot.confirm_pause()
            except Exception:
                self._fault(traceback.format_exc())
            try:
                self._finish("fault" if self.failed else self._result or "aborted")
            except Exception:
                self._fault(traceback.format_exc())
            self._stopped.set()

    def serve(self) -> None:
        if self.stopped:
            raise RuntimeError("PiPER session already finished")
        self._open_writer()
        worker = Thread(target=self._work, name="piper-control")
        worker.start()
        reported = None
        try:
            while not self._stopped.wait(0.005):
                if self._global_shutdown.is_set():
                    self.stop()
                if self._ctx.policy.inference.failed or self.robot.bus.failure or self.robot._failure:
                    raise RuntimeError(self.failure_traceback or "P02 camera or CAN failure")
                if self.preview is not None:
                    self.preview.refresh(self)
                elif self.report and self.phase != reported:
                    reported = self.phase
                    self.report(f"P02 {reported.value}")
        except Exception:
            self._fault(traceback.format_exc())
        finally:
            self.stop()
            worker.join()
            if self.recorder is not None:
                try:
                    self.recorder.close()
                except Exception:
                    self._fault(traceback.format_exc())
            if self.failed:
                self._emit(RolloutEvent.STRATEGY_FAILED)
