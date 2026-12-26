"""PiPER absolute fingertip actions to the driver's physical J7 contract."""

import time
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lerobot.common.piper import ACTION_EE, ACTION_JOINT, ACTION_NAMES, JOINTS
from lerobot.configs import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.datasets.piper.synchronizer import PERIOD
from lerobot.processor import (
    RobotAction,
    RobotActionProcessorStep,
    RobotProcessorPipeline,
    TransitionKey,
    robot_action_observation_to_transition,
    transition_to_robot_action,
)
from lerobot.processor.piper_geometry.calibration import Workspace
from lerobot.utils.rotation import Rotation

from .protection import PiperSDKLimits

URDF = Path(__file__).resolve().parents[5] / "configs/robot/piper_description/piper_no_gripper.urdf"
TCP_FRAME = "gripper_tcp"
EE_KEYS = ACTION_NAMES[ACTION_EE]
J7_KEYS = ACTION_NAMES[ACTION_JOINT]


class PiperIKError(RuntimeError):
    """The selected E10 step cannot be converted into a verified motor target."""


def _encoded_limits(low: np.ndarray, high: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Round both bounds inward to the SDK's millidegree grid."""
    return (
        np.deg2rad(np.ceil(np.rad2deg(low) * 1000) / 1000),
        np.deg2rad(np.floor(np.rad2deg(high) * 1000) / 1000),
    )


def _write_tcp_urdf(path: Path, tool: np.ndarray) -> None:
    """Attach the workspace's full T_E_G to link6 on a private copy of the arm model."""
    tree = ET.parse(URDF)
    model = tree.getroot()
    ET.SubElement(model, "link", name=TCP_FRAME)
    joint = ET.SubElement(model, "joint", name="link6_to_tcp", type="fixed")
    ET.SubElement(joint, "parent", link="link6")
    ET.SubElement(joint, "child", link=TCP_FRAME)
    rpy = Rotation.matrix_to_euler_xyz(tool[:3, :3])[0]
    ET.SubElement(joint, "origin", xyz=" ".join(map(str, tool[:3, 3])), rpy=" ".join(map(str, rpy)))
    tree.write(path, encoding="utf-8")


def tcp_transform(action: np.ndarray) -> np.ndarray:
    """Project the two predicted rotation columns to a right-handed orthonormal frame."""
    if action.shape != (10,) or not np.isfinite(action).all():
        raise PiperIKError("expected ten finite E10 components")
    x, y = action[3:6], action[6:9]
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if min(nx, ny) < 1e-6:
        raise PiperIKError("degenerate Rot6D column")
    x, y = x / nx, y / ny
    y = y - x * (x @ y)
    length = np.linalg.norm(y)
    if length < 1e-4:
        raise PiperIKError("collinear Rot6D columns")
    y = y / length
    target = np.eye(4)
    target[:3, :3] = np.column_stack((x, y, np.cross(x, y)))
    target[:3, 3] = action[:3]
    return target


class PiperInverseKinematics(RobotActionProcessorStep):
    """One Placo solve per selected slot, seeded exclusively by that slot's measured q."""

    def __init__(self, workspace: Workspace) -> None:
        # Keep the optional native extension out of J7 and recording processes.
        from lerobot.model import RobotKinematics

        names = [f"joint{i}" for i in range(1, 7)]
        # RobotKinematics loads its model from a file once, before the hardware opens.
        with TemporaryDirectory(prefix="piper-ik-") as directory:
            path = Path(directory) / "piper_tcp.urdf"
            _write_tcp_urdf(path, workspace.tool)
            try:
                self.kinematics = RobotKinematics(str(path), target_frame_name=TCP_FRAME, joint_names=names)
            except (ImportError, OSError) as exc:
                raise ImportError(
                    "E10 requires Placo in the rollout interpreter. See requirements-piper-ik.txt"
                ) from exc
        self.sdk = PiperSDKLimits()
        robot = self.kinematics.robot
        if list(robot.joint_names()) != names:
            raise ValueError("unexpected PiPER URDF joint order")
        tcp = self.kinematics.forward_kinematics(np.zeros(6))
        flange = robot.get_T_world_frame("link6")
        if not np.allclose(tcp, flange @ workspace.tool, rtol=0, atol=1e-5):
            raise ValueError("PiPER TCP frame does not match workspace T_E_G")
        # Revolute joints preserve the distances between successive origins.
        # Their sum, including the tool, bounds reach independently of IK accuracy.
        origins = [robot.get_T_world_frame(f"link{i}")[:3, 3] for i in range(1, 7)]
        self._shoulder = origins[0].copy()
        segments = np.diff([*origins, tcp[:3, 3]], axis=0)
        self._reach_m = float(np.linalg.norm(segments, axis=1).sum())
        limits = np.array([robot.get_joint_limits(name) for name in names])
        sdk = np.asarray(self.sdk.metadata["joint_rad"])
        self.low, self.high = _encoded_limits(
            np.maximum(limits[:, 0], sdk[:, 0]), np.minimum(limits[:, 1], sdk[:, 1])
        )
        self.kinematics.solver.enable_joint_limits(True)
        # Dampen large Newton updates near wrist singularities.
        self.kinematics.solver.add_regularization_task(1e-4)
        # The entire solve shares one displacement budget, anchored at measured q.
        self.max_delta = np.array(robot.model.velocityLimit[-6:]) * (PERIOD / 1e9)
        if not np.all(np.isfinite(self.max_delta) & (self.max_delta > 0) & (self.low < self.high)):
            raise ValueError("invalid PiPER URDF limits")
        self._set_joint_limits(self.low, self.high)
        self.reset()

    def _set_joint_limits(self, low: np.ndarray, high: np.ndarray) -> None:
        for name, lower, upper in zip(self.kinematics.joint_names, low, high, strict=True):
            self.kinematics.robot.set_joint_limits(name, lower, upper)

    def reset(self) -> None:
        self.last: dict = {}

    def action(self, action: RobotAction) -> RobotAction:
        self.reset()
        start = time.monotonic_ns()
        try:
            obs = self.transition.get(TransitionKey.OBSERVATION)
            if set(action) != set(EE_KEYS) or obs is None or not all(k in obs for k in JOINTS):
                raise PiperIKError("E10 requires a complete absolute TCP target and measured q1..q6")
            candidate = np.array([action[k] for k in EE_KEYS], dtype=float)
            seed = np.array([obs[k] for k in JOINTS], dtype=float)
            return self._solve(candidate, seed)
        finally:
            now = time.monotonic_ns()
            self.last.update(ik_ms=(now - start) / 1e6, ik_ready_ns=now)

    def _solve(self, candidate: np.ndarray, seed: np.ndarray) -> RobotAction:
        target = tcp_transform(candidate)
        if seed.shape != (6,) or not np.isfinite(seed).all():
            raise PiperIKError("invalid measured PiPER joints")
        if np.linalg.norm(target[:3, 3] - self._shoulder) > self._reach_m:
            raise PiperIKError("TCP target beyond PiPER arm and tool reach")
        # Bound the six joints together throughout all of Placo's Newton iterations.
        low, high = _encoded_limits(seed - self.max_delta, seed + self.max_delta)
        low, high = np.maximum(low, self.low), np.minimum(high, self.high)
        if np.any(low > high):
            axis = int(np.argmax(low > high))
            raise PiperIKError(f"J{axis + 1} has no legal target within one slot")
        measured_deg = np.rad2deg(seed)
        # Refresh Placo's frame cache before the first Newton iteration, including after a reset.
        self.kinematics.forward_kinematics(measured_deg)
        try:
            self._set_joint_limits(low, high)
            degrees = self.kinematics.inverse_kinematics(
                current_joint_pos=measured_deg, desired_ee_pose=target
            )
        except RuntimeError as exc:
            raise PiperIKError(f"Placo solve failed: {exc}") from exc
        finally:
            self._set_joint_limits(self.low, self.high)
        q = np.deg2rad(degrees)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise PiperIKError("invalid Placo solution")
        self.last["candidate_j7"] = [*q.tolist(), float(candidate[-1])]
        if np.any((q < self.low - 1e-8) | (q > self.high + 1e-8)):
            raise PiperIKError("Placo result outside PiPER joint limits")
        limited = self.sdk.apply(self.last["candidate_j7"])
        applied = np.asarray(limited[:6])
        if np.max(np.abs(q - applied)) > np.deg2rad(0.00051):
            raise PiperIKError("SDK would clip IK joints")
        # Log how closely the bounded, quantized command follows the requested TCP.
        actual = self.kinematics.forward_kinematics(np.rad2deg(applied))
        if not np.isfinite(actual).all():
            raise PiperIKError("nonfinite PiPER FK pose")
        diff = actual[:3, :3].T @ target[:3, :3]
        mm = float(1000 * np.linalg.norm(actual[:3, 3] - target[:3, 3]))
        deg = float(np.rad2deg(np.arccos(np.clip((np.trace(diff) - 1) / 2, -1, 1))))
        if not np.isfinite([mm, deg]).all():
            raise PiperIKError("nonfinite PiPER FK residual")
        delta = np.abs(applied - seed)
        self.last.update(ik_mm=mm, ik_deg=deg, ik_delta_deg=np.rad2deg(delta).tolist())
        if np.any(delta > self.max_delta):
            axis = int(np.argmax(delta / self.max_delta))
            raise PiperIKError(f"J{axis + 1} change {np.rad2deg(delta[axis]):.3f} deg exceeds one slot")
        self.last["limited_action"] = limited
        return dict(zip(J7_KEYS, limited, strict=True))

    def transform_features(self, features: dict) -> dict:
        return {
            **features,
            PipelineFeatureType.ACTION: {
                k: PolicyFeature(type=FeatureType.ACTION, shape=(1,)) for k in J7_KEYS
            },
        }


def make_piper_ik_processor(workspace: Workspace) -> RobotProcessorPipeline:
    return RobotProcessorPipeline(
        steps=[PiperInverseKinematics(workspace)],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )
