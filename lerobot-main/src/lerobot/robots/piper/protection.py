"""PiPER V3 limits for shadow diagnostics. No CAN port, enable or actuator calls."""

import json
import math
import struct
from pathlib import Path

import numpy as np


def validate_readback(report: dict, interface: str) -> None:
    """Reject partial, mismatched or disabled controller settings before a shadow session."""
    if (
        report["arm"] != "P02"
        or report["sdk_interface"] != "V3"
        or not isinstance(report.get("read_at_ns"), int)
        or report["read_at_ns"] <= 0
        or report["interface"] != interface
        or report["tx_queries"] != 7
        or len(report["replies_hex"]) != 7
    ):
        raise ValueError("expected P02 V3 protection readback for this interface")
    frames = [bytes.fromhex(raw) for raw in report["replies_hex"]]
    if any(len(frame) != 8 for frame in frames):
        raise ValueError("malformed protection reply")
    angles, speeds = [], []
    for i, frame in enumerate(frames[:6], 1):
        motor, high, low, speed = struct.unpack(">BhhHx", frame)
        if i != motor or not -1800 <= low < high <= 1800 or not 0 < speed <= 300:
            raise ValueError(f"invalid joint or speed limit for J{i}")
        angles.append([low / 10, high / 10])
        speeds.append(speed / 100)
    levels = list(frames[6][:6])
    if any(not 1 <= level <= 8 for level in levels):
        raise ValueError("collision protection disabled or invalid on at least one joint")
    if (
        angles != report["joint_deg"]
        or speeds != report["speed_rad_s"]
        or levels != report["collision_levels"]
    ):
        raise ValueError("protection settings disagree with P02 replies")


class PiperProtection:
    """Use the installed SDK's limit functions on a transport-free V3 instance."""

    def __init__(self, path: Path, interface: str):
        from piper_sdk import C_PiperInterface_V3

        if not path.is_file():
            raise FileNotFoundError(f"missing P02 protection snapshot {path}, see introduce.md section 3")
        self.report = json.loads(path.read_text())
        validate_readback(self.report, interface)
        # SDK instances are cached by channel name. Never reuse the live user's driver.
        self._sdk = C_PiperInterface_V3(
            can_name="shadow-no-can",
            can_auto_init=False,
            start_sdk_joint_limit=True,
            start_sdk_gripper_limit=True,
        )
        sdk = self._sdk
        if sdk._arm_can is not None or not sdk._start_sdk_joint_limit or not sdk._start_sdk_gripper_limit:
            raise RuntimeError("expected a transport-free V3 instance with both limits enabled")
        self.speed = np.array(self.report["speed_rad_s"])
        self.bounds = np.rint(np.asarray(self.report["joint_deg"]) * 1000).astype(np.int64)
        for i, bounds in enumerate(self.bounds):
            sdk_bounds = [round(math.degrees(q) * 1000) for q in sdk.GetSDKJointLimitParam(f"j{i + 1}")]
            bounds[0] = max(bounds[0], sdk_bounds[0])
            bounds[1] = min(bounds[1], sdk_bounds[1])
            if bounds[0] >= bounds[1]:
                raise ValueError("incompatible joint limits")
        self.metadata = {
            "controller_snapshot": self.report,
            "sdk_joint_limit": True,
            "sdk_gripper_limit": True,
            "joint_deg": (self.bounds / 1000).tolist(),
            "width_m": list(sdk.GetSDKGripperRangeParam()),
        }

    def check(self, action: np.ndarray, state: np.ndarray, period_s: float) -> dict:
        """Compare the current slot with measured P02 state, in rad and metres."""
        if (
            action.shape != (7,)
            or state.shape != (23,)
            or not np.isfinite(action).all()
            or not np.isfinite(state).all()
            or not math.isfinite(period_s)
            or period_s <= 0
        ):
            raise ValueError("invalid PiPER command, feedback or interval")
        reasons = []
        clipped = []
        for i, q in enumerate(action[:6]):
            key = f"j{i + 1}"
            raw = round(math.degrees(float(q)) * 1000)
            limited = self._sdk._CalJointSDKLimit(raw, key)
            low, high = self.bounds[i]
            limited = int(max(low, min(high, limited)))
            if raw != limited:
                reasons.append(f"{key}_position")
            clipped.append(math.radians(limited / 1000))
        width = round(float(action[6]) * 1_000_000)
        limited_width = self._sdk._CalGripperSDKLimit(width, 0)
        if width != limited_width:
            reasons.append("gripper_width")
        # This is an application-side one-period bound, not firmware interpolation.
        required = np.abs(np.asarray(clipped) - state[:6]) / period_s
        for i in np.flatnonzero(required > self.speed):
            reasons.append(f"j{i + 1}_speed")
        for i in np.flatnonzero(np.abs(state[6:12]) > self.speed):
            reasons.append(f"j{i + 1}_feedback_speed")
        return {
            "limit_reasons": reasons,
            "limits_ok": not reasons,
            "limited_action": [*clipped, limited_width / 1_000_000],
            "required_rad_s": required.tolist(),
        }
