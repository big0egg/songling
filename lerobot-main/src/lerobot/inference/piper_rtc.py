"""Slot-aligned PiPER adapter for the local LeRobot RTC worker."""

from dataclasses import dataclass, replace
from typing import Any

import torch

from lerobot.common.piper import PiperObservationWindow
from lerobot.policies import ChunkPolicySpec, FlowDP3Config, PreTrainedPolicy

from .contracts import ActionChunk, ObservationSnapshot
from .execution import ChunkRequest
from .rtc import RTCInferenceEngine


@dataclass(frozen=True)
class ShadowStep:
    """One preview target and the full canonical prediction from which it came."""

    action: torch.Tensor
    actions: torch.Tensor
    index: int
    remaining: int
    inference_start_ns: int
    source_ns: int
    depth_ns: int
    delay: int
    refill: bool
    network_ms: float | None
    refill_ms: float


@dataclass(frozen=True)
class _Prediction:
    actions: torch.Tensor
    inference_start_ns: int
    source_ns: int
    depth_ns: int
    delay: int
    network_ms: float | None
    refill_ms: float


class PiperRTCInferenceEngine(RTCInferenceEngine):
    """Reserve each request before consuming the old action in that same camera slot.

    Only the worker runs the policy and processors. ChunkRuntime owns the single
    queue, estimates delays, checks generations and merges the normalized prefix.
    """

    @staticmethod
    def validate_policy(policy: PreTrainedPolicy) -> ChunkPolicySpec:
        """Admit chronological FlowDP3 pairs only on the PiPER slot-driven engine."""
        cfg = policy.config
        if isinstance(cfg, FlowDP3Config) and cfg.n_obs_steps == 2:
            spec = policy.chunk_inference_spec()
            if cfg.observation_delta_indices != [-1, 0] or spec.current_observation_only:
                raise ValueError("PiPER dual-frame RTC requires [t-1, t] observations")
            return spec
        return RTCInferenceEngine.validate_policy(policy)

    def __init__(self, **kwargs: Any) -> None:
        """Keep the displayed prediction alongside the native queue."""
        super().__init__(**kwargs)
        self._period_ns = round(1e9 / self._fps)
        self._history = PiperObservationWindow(self._policy.config.n_obs_steps, self._period_ns)
        self._latest: _Prediction | None = None
        self._worker_start_ns = 0
        self._aligned: torch.Tensor | None = None
        self._first_use = False

    def configure_warmup(self, count: int) -> None:
        """Exercise both prefix branches on the worker before accepting live chunks."""
        if self._started:
            raise RuntimeError("Configure PiPER warmup before starting the RTC worker")
        self._compile_warmup_inferences = max(3, count)
        self._compile_warmup_done.clear()

    def dispatch_allowed(self) -> bool:
        """Only the follower uses the native RTC permission and commit path."""
        return self._robot.robot_type == "piper_follower" and not self.failed and super().dispatch_allowed()

    def get_action(self, obs_frame: dict | None = None) -> torch.Tensor | None:
        """Hand the slot selected by tick() to send_next_action exactly once, without another pop."""
        action, self._aligned = self._aligned, None
        return action if self.dispatch_allowed() else None

    def reset(self) -> None:
        """Invalidate the selected step along with the queue."""
        self._aligned = None
        super().reset()
        with self._runtime.lock:
            self._history.clear()
            self._latest = None
            self._first_use = False

    def pause(self) -> None:
        """Prevent a pending step from surviving a pause."""
        self._aligned = None
        super().pause()
        with self._runtime.lock:
            self._history.clear()

    def _next_request(self) -> ChunkRequest | None:
        # The worker clears pending after warmup or acceptance. Only the slot
        # thread can reserve it, so the same frame cannot trigger a second draw.
        with self._obs_lock, self._runtime.lock:
            self._runtime.check_deadlines()
            request = None if self._reset_pending else self._runtime.pending
            if request is not None:
                self._worker_start_ns = round(self._runtime.clock() * 1e9)
            return request

    def _accept_chunk(self, request: ChunkRequest, chunk: ActionChunk) -> bool:
        # Finish CUDA copies outside the queue lock. CPU playback must never wait
        # for a subsequent GPU draw. predict_chunk moves the next prefix back.
        assert chunk.model_actions is not None
        cpu = replace(
            chunk, model_actions=chunk.model_actions.cpu(), canonical_actions=chunk.canonical_actions.cpu()
        )
        events = self._policy.inference_events
        network_ms = events[0].elapsed_time(events[1]) if events is not None else None
        with self._task_lock, self._runtime.lock:
            if not self._runtime.accept(request, cpu, task_version=self._task_version):
                return False
            obs = request.observation
            self._latest = _Prediction(
                cpu.canonical_actions,
                self._worker_start_ns,
                int(obs.observation_id),
                round(obs.capture_time * 1e9),
                request.delay,
                network_ms,
                (self._runtime.clock() - obs.capture_time) * 1000,
            )
            self._first_use = True
            return True

    def tick(self, frame: dict, planned_ns: int, depth_ns: int) -> ShadowStep | str:
        """Advance once per valid camera slot, without blocking for a prediction.

        A string denotes a waiting or exhausted slot. The strategy resets on
        exhaustion, a gap, or an invalid observation. No hold is ever requested.
        """
        self._aligned = None
        with self._task_lock:
            task, version = self._task, self._task_version
        runtime = self._runtime
        with runtime.lock:
            runtime.check_deadlines()
            if self.failed:
                raise RuntimeError(self.failure_traceback or "PiPER RTC worker failed")
            size = self.action_queue.qsize()
            if not runtime.active:
                return "waiting"
            # Sample every slot, including while the worker is busy or the queue is full.
            # Only the current slot timestamps anchor the request and its action zero.
            window = self._history.push(frame, planned_ns, depth_ns)
            if window is None:
                if size or runtime.has_executed or runtime.pending is not None:
                    return "invalid_history"
                return "waiting"
            latest = self._latest
            if size:
                assert latest is not None
                index, remainder = divmod(planned_ns - latest.source_ns, self._period_ns)
                # Native merge already trimmed elapsed *committed* steps. At
                # startup there are no commits, and a draw can also straddle a
                # slot boundary. Skip only the outstanding stale prefix.
                skipped = len(latest.actions) - size
                if remainder or index < skipped:
                    raise RuntimeError("PiPER RTC queue and observation slots diverged")
                if index >= len(latest.actions):
                    return "expired_chunk"
                for _ in range(index - skipped):
                    self.action_queue.get_with_provenance()
            elif runtime.has_executed:
                return "starved"

            if runtime.should_request():
                runtime.begin(ObservationSnapshot(window, depth_ns / 1e9, task, version, str(planned_ns)))
            if not size:
                return "waiting"

            queued = runtime.pop()
            if queued is None:
                raise RuntimeError(self.failure_traceback or "PiPER RTC preview action unavailable")
            action, source = queued
            if source.observation_id != str(latest.source_ns):
                raise RuntimeError("PiPER RTC preview source mismatch")
            if self._robot.robot_type == "piper_follower":
                self._aligned = action
            first, self._first_use = self._first_use, False
            return ShadowStep(
                action,
                latest.actions.unsqueeze(0),
                index,
                self.action_queue.qsize(),
                latest.inference_start_ns,
                latest.source_ns,
                latest.depth_ns,
                latest.delay,
                first,
                latest.network_ms if first else None,
                latest.refill_ms,
            )
