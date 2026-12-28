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

from lerobot.common.piper import (
    ACTION_EE,
    ACTION_JOINT,
    ACTION_NAMES,
    DISTANCE,
    GRIP,
    STATE_NAMES,
    PiperObservationWindow,
)
from lerobot.datasets.piper import load_task
from lerobot.datasets.piper.sampling import ActionSampling, sampling_for_run
from lerobot.datasets.piper.synchronizer import PERIOD
from lerobot.inference import PiperRTCInferenceEngine, RTCInferenceConfig, SyncInferenceConfig
from lerobot.policies import FlowDP3Config
from lerobot.processor.piper_geometry.calibration import Workspace
from lerobot.robots.piper import PiperObserverConfig
from lerobot.robots.piper.robot_kinematic_processor import PiperIKError, PiperInverseKinematics

from ..configs import PiperShadowStrategyConfig, RolloutConfig
from ..context import RolloutContext
from ..controller import LinkedEvent
from .core import RolloutStrategy
from .piper_metrics import ShadowLog

logger = logging.getLogger(__name__)


def prepare_acceleration(robot, policy, cfg: PiperShadowStrategyConfig) -> None:
    """Configure point sampling before graph capture, warmup and hardware connection."""
    centers = cfg.d_sa_centers
    if centers is not None and policy.config.ablation == "D":
        if (
            len(centers) != 2
            or any(type(n) is not int for n in centers)
            or not 0 < centers[1] <= centers[0] <= policy.config.num_points
        ):
            raise ValueError("d_sa_centers requires 0 < SA2 <= SA1 <= input point count")
        policy.cloud_encoder.num_centers = centers
    logger.info(
        "PiPER point sampling: FPS=%s, SA1/SA2=%s",
        policy.config.num_points,
        policy.cloud_encoder.num_centers,
    )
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


def _validate_statistics(
    folder: Path, joint_mode: str = "absolute", action_key: str = ACTION_JOINT, n_obs_steps: int = 1
) -> None:
    """Check normalization in policy coordinates, before conversion to physical joints."""
    if action_key not in ACTION_NAMES or joint_mode not in ("absolute", "relative"):
        raise ValueError("unknown PiPER action contract")
    if action_key == ACTION_EE and joint_mode != "absolute":
        raise ValueError("E10 requires absolute TCP actions")
    size_action = len(ACTION_NAMES[action_key])
    loaded = []
    relative = "relative_actions_processor"
    absolute = "absolute_actions_processor"
    for filename, key, conversion in (
        ("policy_preprocessor.json", "normalizer_processor", relative),
        ("policy_postprocessor.json", "unnormalizer_processor", absolute),
    ):
        steps = json.loads((folder / filename).read_text())["steps"]
        # A relative offset sent as an absolute position is a valid-looking but unsafe J7.
        transforms = [s for s in steps if s["registry_name"] in (relative, absolute)]
        if joint_mode == "relative":
            if len(transforms) != 1 or transforms[0]["registry_name"] != conversion:
                raise ValueError(f"relative J7 requires {conversion}")
            config = transforms[0]["config"]
            if config.get("enabled") is not True:
                raise ValueError(f"disabled J7 conversion: {conversion}")
            if conversion == relative and config.get("reference_index", 0) != n_obs_steps - 1:
                raise ValueError("relative J7 requires the current frame as reference")
            if conversion == relative and (
                config.get("action_names") != list(ACTION_NAMES[ACTION_JOINT])
                or config.get("exclude_joints") != list(GRIP)
            ):
                raise ValueError("relative J7 must convert q1..q6 and preserve gripper_width")
            names = [s["registry_name"] for s in steps if s["registry_name"] in (key, conversion)]
            if names != ([relative, key] if conversion == relative else [key, absolute]):
                raise ValueError(f"incorrect relative J7 processor order in {filename}")
        elif transforms:
            kind = "E10" if action_key == ACTION_EE else "J7"
            raise ValueError(f"absolute {kind} checkpoint contains relative action processors")
        normalizers = [s for s in steps if s["registry_name"] == key]
        if len(normalizers) != 1 or not normalizers[0].get("state_file"):
            raise ValueError(f"missing {key} training statistics")
        features = normalizers[0].get("config", {}).get("features", {})
        if "action" in features and features["action"]["shape"] != [size_action]:
            raise ValueError(f"invalid {key} action shape for {action_key}")
        loaded.append(load_file(folder / normalizers[0]["state_file"]))
    for name, size in (("observation.state", len(STATE_NAMES)), ("action", size_action)):
        for stat in ("mean", "std"):
            key = f"{name}.{stat}"
            value = loaded[0].get(key)
            if (
                value is None
                or value.shape != (size,)
                or not torch.isfinite(value).all()
                or (stat == "std" and (value <= 0).any())
            ):
                raise ValueError(f"invalid {key} for {action_key}, expected {size} finite values")
            if name == "action" and (key not in loaded[1] or not torch.equal(value, loaded[1][key])):
                raise ValueError(f"mismatched {key}")


def validate_shadow(cfg: RolloutConfig) -> tuple[Workspace, float]:
    """Called before any hardware, teleop or remote session is created."""
    if type(cfg.robot) is not PiperObserverConfig or type(cfg.strategy) is not PiperShadowStrategyConfig:
        raise ValueError("piper_observer and piper_shadow must be used together")
    return validate_policy(cfg)


def validate_policy(cfg: RolloutConfig) -> tuple[Workspace, float]:
    """Shared local FlowDP3 checkpoint and observation contract."""
    if (
        not isinstance(cfg.inference, (SyncInferenceConfig, RTCInferenceConfig))
        or cfg.teleop is not None
        or cfg.planner is not None
        or cfg.return_to_initial_position
        or cfg.interpolation_multiplier != 1
        or cfg.use_torch_compile
        or cfg.rename_map
    ):
        raise ValueError(
            "shadow requires local sync or guided RTC, no teleop/planner and --return_to_initial_position=false"
        )
    if cfg.fps != 10 or cfg.strategy.warmup < 1 or not math.isfinite(cfg.duration) or cfg.duration < 0:
        raise ValueError("shadow requires 10 Hz, warmup >= 1 and duration >= 0")
    policy = cfg.policy
    if (
        not isinstance(policy, FlowDP3Config)
        or policy.action_key not in ACTION_NAMES
        or policy.cloud_key != DISTANCE
        or policy.num_points != 2048
        or policy.use_amp
        or policy.use_peft
        or not policy.pretrained_path
    ):
        raise ValueError("expected a local FP32 FlowDP3 J7 or E10 checkpoint with 2048 vector points")
    policy.validate_features()
    if isinstance(cfg.inference, RTCInferenceConfig):
        rtc = cfg.inference.rtc
        if (
            not rtc.enabled
            or rtc.mode != "guided"
            or policy.ablation != "D"
            or cfg.strategy.cuda_graphs
            or not 0 < rtc.execution_horizon <= cfg.inference.queue_threshold < policy.horizon
            or not math.isfinite(rtc.max_guidance_weight)
        ):
            raise ValueError("shadow requires guided D RTC, eager inference and 0 < prefix <= threshold < 16")
    elif policy.rtc_config is not None and policy.rtc_config.enabled:
        raise ValueError("Sync requires a policy without active RTC guidance")
    task, recording = load_task(cfg.strategy.task_id)
    folder = Path(policy.pretrained_path)
    run = json.loads((folder.parent / "run.json").read_text())
    if run["policy"].get("n_obs_steps") != policy.n_obs_steps:
        raise ValueError("FlowDP3 n_obs_steps differs from run.json")
    sampling = sampling_for_run(run, policy.horizon, task.directory)
    if sampling.target_action_fps != cfg.fps:
        raise ValueError(
            f"checkpoint action rate {sampling.target_action_fps} Hz differs from rollout {cfg.fps} Hz"
        )
    sampling_file = folder / "sampling.json"
    if ("sampling" in run or sampling_file.exists()) and (
        not sampling_file.is_file()
        or ActionSampling.from_metadata(json.loads(sampling_file.read_text()), policy.horizon) != sampling
    ):
        raise ValueError("missing or inconsistent sampling.json and run.json")
    ws = Workspace(json.loads(cfg.robot.workspace.read_text()))
    ws.require_real()
    if ws.profile["calibration_id"] != run["calibration_id"] or ws.geometry.num_points != policy.num_points:
        raise ValueError("training workspace or point count mismatch")
    if (task.task_id, task.name) != (run["task_id"], run["task"]):
        raise ValueError("task mismatch")
    saved_policy = {"joint_mode": "absolute", "action_key": ACTION_JOINT, **run["policy"]}
    if any(getattr(policy, k) != (tuple(v) if isinstance(v, list) else v) for k, v in saved_policy.items()):
        raise ValueError("checkpoint policy differs from run.json")
    _validate_statistics(folder, policy.joint_mode, policy.action_key, policy.n_obs_steps)
    if cfg.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("PiPER shadow requires a working CUDA device")
    cfg.task = task.description
    cfg.tf32 = False
    return ws, recording["max_sync_ms"]


def decode_prediction(
    first, chunk, workspace: Workspace, index: int = 0, action_key: str = ACTION_JOINT
) -> tuple[np.ndarray, np.ndarray]:
    size = len(ACTION_NAMES[action_key])
    if (
        chunk.shape not in ((1, 8, size), (1, 16, size))
        or first.shape != (size,)
        or not 0 <= index < chunk.shape[1]
        or not torch.allclose(first, chunk[0, index])
    ):
        raise ValueError("unexpected action shape or engine action differs from the queued step")
    actions = chunk[0].detach().cpu().numpy()
    if not np.isfinite(actions).all():
        raise ValueError(f"nonfinite {action_key}")
    if action_key == ACTION_EE:
        return actions, actions[:, :3]
    tcp = np.stack([workspace.target_pose(q[:6])[:3] for q in actions])
    return actions, tcp


class PiperShadowStrategy(RolloutStrategy):
    execution = False
    ik: PiperInverseKinematics | None = None

    def _dispatch(self, ctx: RolloutContext, row: dict) -> None:
        """Run the same E10 processor for diagnosis without calling the driver."""
        if self.ik is not None:
            candidate = dict(zip(ACTION_NAMES[ACTION_EE], row["candidate"], strict=True))
            obs = dict(zip(STATE_NAMES, row["state"], strict=True))
            ctx.processors.robot_action_processor((candidate, obs))

    def _interrupt(self, reason: str) -> None:
        if self.execution:
            raise RuntimeError(f"P02 control interrupted by {reason}")

    def setup(self, ctx: RolloutContext) -> None:
        self.log = None
        self.preview = None
        if isinstance(ctx.policy.inference, PiperRTCInferenceEngine):
            ctx.policy.inference.configure_warmup(self.config.warmup)
        super().setup(ctx)
        robot = ctx.hardware.robot_wrapper.inner
        policy = ctx.policy.policy
        if next(policy.parameters()).device.type != "cuda":
            raise RuntimeError("policy is not on CUDA")
        if (
            tuple(ctx.data.ordered_action_keys) != ACTION_NAMES[policy.config.action_key]
            or tuple(ctx.data.dataset_features["observation.state"]["names"]) != STATE_NAMES
        ):
            raise ValueError("PiPER column order mismatch")
        if policy.config.action_key == ACTION_EE:
            self.ik = ctx.processors.robot_action_processor.get_step(PiperInverseKinematics)
            if self.ik is None:
                raise RuntimeError("PiPER E10 processor missing")
        self.log = ShadowLog(
            robot,
            ctx.runtime.cfg,
            sa_centers=policy.cloud_encoder.num_centers,
            cuda_graphs=policy.inference_graph is not None,
            compact=self.execution and isinstance(ctx.runtime.shutdown_event, LinkedEvent),
        )
        if self.config.visualize:
            from .piper_preview import ShadowPreview

            shutdown = ctx.runtime.shutdown_event
            # Window close / Q ends the whole session, even between two /start commands.
            self.preview = ShadowPreview(
                shutdown.parent if isinstance(shutdown, LinkedEvent) else shutdown,
                robot.workspace.geometry,
                execution=self.execution,
                home_on_start=self.execution and robot.config.home_on_start,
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
            if isinstance(engine, PiperRTCInferenceEngine):
                while not engine.ready:
                    if time.monotonic() > deadline or ctx.runtime.shutdown_event.is_set():
                        raise RuntimeError("RTC warmup interrupted or timed out")
                    sample = robot.sample
                    if sample.state is not None:
                        engine.tick(sample.inputs(), sample.metrics["planned_ns"], sample.metrics["depth_ns"])
                    else:
                        engine.reset()
                    ctx.hardware.robot_wrapper.get_observation()
                if engine.failed:
                    raise RuntimeError(engine.failure_traceback)
            else:
                history = PiperObservationWindow(policy.config.n_obs_steps, PERIOD)
                warmup = None
                while warmup is None:
                    if time.monotonic() > deadline or ctx.runtime.shutdown_event.is_set():
                        raise RuntimeError("Sync observation warmup interrupted or timed out")
                    sample = robot.sample
                    if sample.state is None:
                        history.clear()
                    else:
                        warmup = history.push(
                            sample.inputs(), sample.metrics["planned_ns"], sample.metrics["depth_ns"]
                        )
                    if warmup is None:
                        ctx.hardware.robot_wrapper.get_observation()
                for _ in range(self.config.warmup):
                    policy.drop_queued_actions()
                    engine.get_action(warmup)
        torch.cuda.synchronize()
        engine.reset()
        engine.pause()
        torch.cuda.reset_peak_memory_stats()
        if self.execution and robot.config.home_on_start:
            logger.warning(
                "P02 will home before /start: joints %s deg, gripper %g mm, speed %d%%",
                robot.config.home_joint_deg,
                robot.config.home_gripper_width_mm,
                robot.config.home_speed_percent,
            )
        logger.info(
            "P02 warmup complete, %s. Logs in %s", "live" if self.execution else "TX disabled", robot.root
        )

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
        if self.preview and not self.execution:
            self.preview.history.clear()
        # Native CUDA conv1d can be faster on very short sequences. Limit this
        # choice to this session, including exception and interruption paths.
        try:
            with torch.backends.cudnn.flags(enabled=self.config.use_cudnn, allow_tf32=False):
                self._predict(ctx)
        finally:
            self.log.end(robot)
            engine.pause()
            engine.reset()

    def _predict(self, ctx: RolloutContext) -> None:
        engine = self._require_engine()
        wrapper = ctx.hardware.robot_wrapper
        robot = wrapper.inner
        cfg = ctx.runtime.cfg
        policy = ctx.policy.policy
        rtc = isinstance(engine, PiperRTCInferenceEngine)
        sync_history = PiperObservationWindow(policy.config.n_obs_steps, PERIOD)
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
                self._interrupt("missing observation slot")
                sync_history.clear()
                engine.reset()  # A superseded slot must never shift the remaining targets.
            last_slot = row["planned_ns"]
            row.update(inference_mode="rtc" if rtc else "sync", dispatch_allowed=False)
            if robot.bus.failure is not None:
                raise RuntimeError("P02 feedback fault during inference") from robot.bus.failure
            if sample.state is None or row["depth_ns"] < start_ns:
                sync_history.clear()
                engine.reset()
                row.update(status="invalid" if sample.state is None else "priming")
                self.log.write(row)
                # Allow startup to find a first complete frame, never resume through
                # a gap once any command was submitted.
                if sample.state is None and (
                    self.log.count or time.monotonic_ns() - start_ns > 2_000_000_000
                ):
                    self._interrupt(f"invalid observation: {row.get('error')}")
                if self.preview:
                    self.preview.update(sample, None, self.log.fps)
                continue
            obs = sample.inputs()
            start = time.monotonic_ns()
            if rtc:
                result = engine.tick(obs, last_slot, row["depth_ns"])
                if isinstance(result, str):
                    if result != "waiting":
                        engine.reset()
                    row.update(status=result, queue_remaining=0)
                    self.log.write(row)
                    if result != "waiting":
                        self._interrupt(result)
                    if self.preview:
                        self.preview.update(sample, None, self.log.fps)
                    continue
                first, chunk, index = result.action, result.actions, result.index
                chunk_start, chunk_depth = result.source_ns, result.depth_ns
                remaining, network_ms = result.remaining, result.network_ms
                row.update(
                    refill=result.refill,
                    inference_start_ns=result.inference_start_ns,
                    inference_delay=result.delay,
                    trimmed_steps=index if result.refill else None,
                    refill_ms=result.refill_ms if result.refill else None,
                )
            else:
                window = sync_history.push(obs, last_slot, row["depth_ns"])
                if window is None:
                    engine.reset()
                    row.update(status="priming", queue_remaining=0)
                    self.log.write(row)
                    if self.preview:
                        self.preview.update(sample, None, self.log.fps)
                    continue
                engine.notify_observation(window)
                first = engine.get_action(window)
                index = policy.action_index
                if index == 0:
                    chunk_start, chunk_depth = last_slot, row["depth_ns"]
                chunk = ctx.policy.postprocessor(policy.last_action_chunk)
                remaining = policy.count_queued_actions()
                network_ms = self.events[0].elapsed_time(self.events[1]) if index == 0 else None
                row.update(refill=index == 0, inference_start_ns=start if index == 0 else None)
            inferred = time.monotonic_ns()
            if ctx.runtime.shutdown_event.is_set():
                break
            if chunk_start is None or chunk_depth is None or chunk_start + index * PERIOD != last_slot:
                raise RuntimeError("action queue out of sync with observation slots")
            actions, tcp = decode_prediction(first, chunk, robot.workspace, index, policy.config.action_key)
            limited_action = None if self.ik is not None else robot.sdk_limits.apply(actions[index])
            if robot.bus.failure is not None:
                raise RuntimeError("P02 feedback fault during inference") from robot.bus.failure
            ready = time.monotonic_ns()
            elapsed = (ready - row["depth_ns"]) / 1e6
            deadline = min(row["depth_ns"] + PERIOD, chunk_depth + (index + 1) * PERIOD)
            status = "valid"
            if ready >= deadline:
                status = "expired"
                sync_history.clear()
                engine.reset()
            row.update(
                status=status,
                chunk_planned_ns=chunk_start,
                chunk_depth_ns=chunk_depth,
                action_index=index,
                queue_remaining=remaining if status == "valid" else 0,
                candidate=actions[index].tolist(),
                limited_action=limited_action,
                deadline_ns=deadline,
                dispatch_allowed=False,
                queue_ms=(start - row["observation_ready_ns"]) / 1e6,
                slot_start_ns=start,
                ready_ns=ready,
                network_ms=network_ms,
                engine_ms=(inferred - start) / 1e6,
                check_ms=(ready - inferred) / 1e6,
                total_ms=elapsed,
                vram_mib=torch.cuda.memory_allocated() / 2**20,
                state=sample.state.tolist(),
                actions=actions.tolist(),
                tcp=tcp.tolist(),
            )
            if self.ik is not None:
                self.ik.reset()
            try:
                if status == "valid":
                    self._dispatch(ctx, row)
                else:
                    self._interrupt(status)
            except PiperIKError as exc:
                row.update(status="ik_failed", dispatch_error=str(exc), queue_remaining=0)
                if self.execution:
                    raise  # The session revokes the segment and requests a stop.
                engine.reset()
            except Exception as exc:
                row["dispatch_error"] = str(exc)
                raise
            finally:
                if self.ik is not None and self.ik.last:
                    row.update(self.ik.last)
                    done = row["ik_ready_ns"]
                    row.update(
                        ready_ns=done,
                        total_ms=(done - row["depth_ns"]) / 1e6,
                        check_ms=(done - inferred) / 1e6,
                    )
                    if done >= deadline and row["status"] == "valid":
                        row.update(status="expired", queue_remaining=0)
                        if not self.execution:
                            engine.reset()
                self.log.write(row)
            if self.preview:
                self.preview.update(sample, tcp[index:], self.log.fps)
            if time.monotonic() - last_report >= 5:
                last_report = time.monotonic()
                logger.info(
                    "PiPER %s %.2f Hz | step %d/%d | geometry %.1f | engine %.1f | total %.1f ms | %s",
                    row["inference_mode"],
                    self.log.fps,
                    index + 1,
                    len(actions),
                    row["geometry_ms"],
                    row["engine_ms"],
                    row["total_ms"],
                    row["status"],
                )

    def teardown(self, ctx: RolloutContext) -> None:
        # Never invoke an actuator helper (including hold/home) on any exit path.
        robot = ctx.hardware.robot_wrapper.inner
        try:
            try:
                if self._engine is not None:
                    self._engine.stop()
                ctx.policy.policy.inference_events = None
                ctx.policy.policy.inference_graph = None
            finally:
                robot.disconnect()
        finally:
            try:
                if self.preview:
                    self.preview.close()
            finally:
                if self.log:
                    self.log.finish(robot)
