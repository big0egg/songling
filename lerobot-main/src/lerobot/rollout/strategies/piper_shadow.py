"""Local FlowDP3 prediction on live PiPER observations. Never dispatch motor commands."""

import json
import logging
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from lerobot.common.piper import ACTION_JOINT, ACTION_NAMES, DISTANCE, STATE_NAMES
from lerobot.datasets.piper import load_task
from lerobot.datasets.piper.synchronizer import PERIOD
from lerobot.inference import SyncInferenceConfig
from lerobot.policies import FlowDP3Config
from lerobot.processor.piper_geometry.calibration import Workspace
from lerobot.robots.piper import PiperObserverConfig

from ..configs import PiperShadowStrategyConfig, RolloutConfig
from ..context import RolloutContext
from ..controller import LinkedEvent
from .core import RolloutStrategy
from .piper_metrics import ShadowLog

logger = logging.getLogger(__name__)


def prepare_acceleration(robot, policy, cfg: PiperShadowStrategyConfig) -> None:
    """Warm up optional CUDA resources before the camera/CAN reader thread starts."""
    if cfg.gpu_geometry:
        try:
            from lerobot.processor.piper_geometry.cuda_geometry import CudaGeometry

            robot.gpu_geometry = CudaGeometry(robot.workspace.geometry)
        except (ImportError, RuntimeError, TypeError, ValueError, OSError, AttributeError) as exc:
            logger.warning("CUDA point cloud unavailable, using CPU: %s", exc)
    if cfg.cuda_graphs:
        try:
            with torch.backends.cudnn.flags(enabled=cfg.use_cudnn, allow_tf32=False):
                policy.enable_inference_graph()
        except (RuntimeError, ValueError) as exc:
            logger.warning("Graph capture unavailable, using eager inference: %s", exc)
    logger.info(
        "Shadow GPU geometry=%s, CUDA graphs=%s",
        robot.gpu_geometry is not None,
        policy.inference_graph is not None,
    )


def _validate_statistics(folder: Path) -> None:
    """Require matching, finite training statistics even when there is no local dataset."""
    loaded = []
    for filename, key in (
        ("policy_preprocessor.json", "normalizer_processor"),
        ("policy_postprocessor.json", "unnormalizer_processor"),
    ):
        steps = json.loads((folder / filename).read_text())["steps"]
        files = [s.get("state_file") for s in steps if s["registry_name"] == key]
        if len(files) != 1 or not files[0]:
            raise ValueError(f"missing {key} training statistics")
        loaded.append(load_file(folder / files[0]))
    for name, size in (("observation.state", 23), ("action", 7)):
        for stat in ("mean", "std"):
            key = f"{name}.{stat}"
            value = loaded[0].get(key)
            if (
                value is None
                or value.shape != (size,)
                or not torch.isfinite(value).all()
                or (stat == "std" and (value <= 0).any())
            ):
                raise ValueError(f"invalid {key}")
            if name == "action" and (key not in loaded[1] or not torch.equal(value, loaded[1][key])):
                raise ValueError(f"mismatched {key}")


def validate_shadow(cfg: RolloutConfig) -> tuple[Workspace, float]:
    """Called before any hardware, teleop or remote session is created."""
    if not isinstance(cfg.robot, PiperObserverConfig) or not isinstance(
        cfg.strategy, PiperShadowStrategyConfig
    ):
        raise ValueError("piper_observer and piper_shadow must be used together")
    if (
        not isinstance(cfg.inference, SyncInferenceConfig)
        or cfg.teleop is not None
        or cfg.planner is not None
        or cfg.return_to_initial_position
        or cfg.interpolation_multiplier != 1
        or cfg.use_torch_compile
        or cfg.rename_map
    ):
        raise ValueError(
            "shadow requires plain sync, no teleop/planner and --return_to_initial_position=false"
        )
    if cfg.fps != 10 or cfg.strategy.warmup < 1 or not math.isfinite(cfg.duration) or cfg.duration < 0:
        raise ValueError("shadow requires 10 Hz, warmup >= 1 and duration >= 0")
    policy = cfg.policy
    if (
        not isinstance(policy, FlowDP3Config)
        or policy.action_key != ACTION_JOINT
        or policy.cloud_key != DISTANCE
        or policy.num_points != 2048
        or policy.use_amp
        or policy.use_peft
        or not policy.pretrained_path
    ):
        raise ValueError("expected a local FP32 FlowDP3 J7 checkpoint with 2048 vector points")
    task, recording = load_task(cfg.strategy.task_id)
    folder = Path(policy.pretrained_path)
    run = json.loads((folder.parent / "run.json").read_text())
    ws = Workspace(json.loads(cfg.robot.workspace.read_text()))
    ws.require_real()
    if ws.profile["calibration_id"] != run["calibration_id"] or ws.geometry.num_points != policy.num_points:
        raise ValueError("training workspace or point count mismatch")
    if recording["fps"] != cfg.fps or (task.task_id, task.name) != (run["task_id"], run["task"]):
        raise ValueError("task or recording rate mismatch")
    if any(getattr(policy, k) != (tuple(v) if isinstance(v, list) else v) for k, v in run["policy"].items()):
        raise ValueError("checkpoint policy differs from run.json")
    _validate_statistics(folder)
    if cfg.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("PiPER shadow requires a working CUDA device")
    cfg.task = task.description
    cfg.tf32 = False
    return ws, recording["max_sync_ms"]


def decode_prediction(first, chunk, workspace: Workspace, index: int = 0) -> tuple[np.ndarray, np.ndarray]:
    if (
        chunk.shape != (1, 8, 7)
        or first.shape != (7,)
        or not 0 <= index < 8
        or not torch.allclose(first, chunk[0, index])
    ):
        raise ValueError("unexpected action shape or engine action differs from the queued step")
    actions = chunk[0].detach().cpu().numpy()
    if not np.isfinite(actions).all():
        raise ValueError("nonfinite J7")
    tcp = np.stack([workspace.target_pose(q[:6])[:3] for q in actions])
    return actions, tcp


class PiperShadowStrategy(RolloutStrategy):
    def setup(self, ctx: RolloutContext) -> None:
        self.log = None
        self.preview = None
        super().setup(ctx)
        robot = ctx.hardware.robot_wrapper.inner
        policy = ctx.policy.policy
        if next(policy.parameters()).device.type != "cuda":
            raise RuntimeError("policy is not on CUDA")
        if (
            tuple(ctx.data.ordered_action_keys) != ACTION_NAMES[ACTION_JOINT]
            or tuple(ctx.data.dataset_features["observation.state"]["names"]) != STATE_NAMES
        ):
            raise ValueError("PiPER column order mismatch")
        self.log = ShadowLog(robot, ctx.runtime.cfg, cuda_graphs=policy.inference_graph is not None)
        if self.config.visualize:
            from .piper_preview import ShadowPreview

            shutdown = ctx.runtime.shutdown_event
            # Window close / Q ends the whole session, even between two /start commands.
            self.preview = ShadowPreview(
                shutdown.parent if isinstance(shutdown, LinkedEvent) else shutdown, robot.workspace.geometry
            )
        self.events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        policy.inference_events = self.events
        engine = self._require_engine()
        engine.resume()
        # Use real inputs and exclude initialization, allocations and warmup from the distribution.
        deadline = time.monotonic() + 10
        while robot.sample.state is None:
            if time.monotonic() > deadline or ctx.runtime.shutdown_event.is_set():
                raise RuntimeError(f"no valid observation: {robot.sample.metrics.get('error')}")
            ctx.hardware.robot_wrapper.get_observation()
        with torch.backends.cudnn.flags(enabled=self.config.use_cudnn, allow_tf32=False):
            for _ in range(self.config.warmup):
                policy.drop_queued_actions()
                engine.get_action(robot.sample.inputs())
        torch.cuda.synchronize()
        engine.reset()
        engine.pause()
        torch.cuda.reset_peak_memory_stats()
        logger.info("Shadow ready, TX disabled. Logs in %s", robot.root)

    def bind_interactive_commands(self, dispatch: Callable[[str], None]) -> None:
        if self.preview is not None:
            self.preview.bind_commands(dispatch)

    def on_idle(self, ctx: RolloutContext) -> None:
        # Keep capture health checks and Tk's event loop alive without running the policy.
        wrapper = ctx.hardware.robot_wrapper
        wrapper.get_observation()
        if self.preview:
            self.preview.update(wrapper.inner.sample, None, 0.0)

    @torch.inference_mode()
    def run(self, ctx: RolloutContext) -> None:
        robot = ctx.hardware.robot_wrapper.inner
        engine = self._require_engine()
        engine.resume()
        self.log.begin(robot)
        if self.preview:
            self.preview.history.clear()
        # Native CUDA conv1d can be faster on very short sequences. Limit this
        # choice to this session, including exception and interruption paths.
        try:
            with torch.backends.cudnn.flags(enabled=self.config.use_cudnn, allow_tf32=False):
                self._predict(ctx)
        finally:
            self.log.end(robot)
            engine.reset()

    def _predict(self, ctx: RolloutContext) -> None:
        engine = self._require_engine()
        wrapper = ctx.hardware.robot_wrapper
        robot = wrapper.inner
        cfg = ctx.runtime.cfg
        policy = ctx.policy.policy
        last_slot = None
        chunk_start = None
        chunk_depth = None
        # Sampler is the sole 10 Hz clock. Extra timer.wait() would add a second clock.
        start_ns = time.monotonic_ns()
        last_report = time.monotonic()
        while not ctx.runtime.shutdown_event.is_set():
            if cfg.duration and time.monotonic() - self.log.started >= cfg.duration:
                break
            wrapper.get_observation()
            if self.preview:
                self.preview.poll()
            if ctx.runtime.shutdown_event.is_set() or (
                cfg.duration and time.monotonic() - self.log.started >= cfg.duration
            ):
                break
            sample = robot.sample
            row = sample.metrics
            if row["planned_ns"] < start_ns:
                continue  # Drop pending warmup samples from the measurement window.
            if last_slot is not None and row["planned_ns"] - last_slot != PERIOD:
                engine.reset()  # A superseded slot must never shift the remaining targets.
            last_slot = row["planned_ns"]
            # Never condition the first draw on a frame from before /start.
            if (
                sample.state is None
                or robot.previous is None
                or robot.previous.metrics["planned_ns"] < start_ns
                or robot.previous.metrics["depth_ns"] < start_ns
            ):
                engine.reset()
                row.update(status="invalid" if sample.state is None else "priming")
                self.log.write(row)
                if self.preview:
                    self.preview.update(sample, None, self.log.fps)
                continue
            obs = sample.pair(robot.previous)
            engine.notify_observation(obs)
            start = time.monotonic_ns()
            first = engine.get_action(obs)
            inferred = time.monotonic_ns()
            if ctx.runtime.shutdown_event.is_set():
                break
            index = policy.action_index
            if index == 0:
                chunk_start, chunk_depth = last_slot, row["depth_ns"]
            if chunk_start is None or chunk_depth is None or chunk_start + index * PERIOD != last_slot:
                raise RuntimeError("action queue out of sync with observation slots")
            chunk = ctx.policy.postprocessor(policy.last_action_chunk)
            actions, tcp = decode_prediction(first, chunk, robot.workspace, index)
            limited_action = robot.sdk_limits.apply(actions[index])
            if robot.bus.failure is not None:
                raise RuntimeError("P02 feedback fault during inference") from robot.bus.failure
            ready = time.monotonic_ns()
            elapsed = (ready - row["depth_ns"]) / 1e6
            deadline = min(row["depth_ns"] + PERIOD, chunk_depth + (index + 1) * PERIOD)
            status = "valid"
            if ready >= deadline:
                status = "expired"
                engine.reset()
            row.update(
                status=status,
                chunk_planned_ns=chunk_start,
                chunk_depth_ns=chunk_depth,
                action_index=index,
                queue_remaining=policy.count_queued_actions(),
                candidate=actions[index].tolist(),
                limited_action=limited_action,
                deadline_ns=deadline,
                dispatch_allowed=False,
                previous_depth_ns=robot.previous.metrics["depth_ns"],
                previous_planned_ns=robot.previous.metrics["planned_ns"],
                queue_ms=(start - row["observation_ready_ns"]) / 1e6,
                inference_start_ns=start,
                ready_ns=ready,
                network_ms=self.events[0].elapsed_time(self.events[1]) if index == 0 else None,
                engine_ms=(inferred - start) / 1e6,
                check_ms=(ready - inferred) / 1e6,
                total_ms=elapsed,
                vram_mib=torch.cuda.memory_allocated() / 2**20,
                state=sample.state.tolist(),
                actions=actions.tolist(),
                tcp=tcp.tolist(),
            )
            self.log.write(row)
            if self.preview:
                self.preview.update(sample, tcp[index:], self.log.fps)
            if time.monotonic() - last_report >= 5:
                last_report = time.monotonic()
                logger.info(
                    "Shadow %.2f Hz | step %d/8 | geometry %.1f | engine %.1f | total %.1f ms | %s",
                    self.log.fps,
                    index + 1,
                    row["geometry_ms"],
                    row["engine_ms"],
                    elapsed,
                    status,
                )

    def teardown(self, ctx: RolloutContext) -> None:
        # Never invoke an actuator helper (including hold/home) on any exit path.
        robot = ctx.hardware.robot_wrapper.inner
        try:
            try:
                ctx.policy.policy.inference_events = None
                ctx.policy.policy.inference_graph = None
                if self._engine is not None:
                    self._engine.stop()
            finally:
                robot.disconnect()
        finally:
            try:
                if self.preview:
                    self.preview.close()
            finally:
                if self.log:
                    self.log.finish(robot)
