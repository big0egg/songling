"""Preview the PiPER SDK's native position limits without a CAN transport."""

import math

import numpy as np


class PiperSDKLimits:
    """Convert J7 units and call the same limit functions as JointCtrl and GripperCtrl_V3."""

    def __init__(self) -> None:
        from piper_sdk import C_PiperInterface_V3

        # SDK instances are cached by channel name. Never reuse a live driver.
        self._sdk = C_PiperInterface_V3(
            can_name="shadow-no-can",
            can_auto_init=False,
            start_sdk_joint_limit=True,
            start_sdk_gripper_limit=True,
        )
        sdk = self._sdk
        if sdk._arm_can is not None or not sdk._start_sdk_joint_limit or not sdk._start_sdk_gripper_limit:
            raise RuntimeError("expected a transport-free V3 instance with both limits enabled")
        self.metadata = {
            "joint_rad": [list(sdk.GetSDKJointLimitParam(f"j{i}")) for i in range(1, 7)],
            "width_m": list(sdk.GetSDKGripperRangeParam()),
        }

    def apply(self, action: np.ndarray) -> list[float]:
        """Convert rad and metres to the SDK's millidegrees and micrometres, then back."""
        joints = []
        for i, angle in enumerate(action[:6], 1):
            target = round(math.degrees(float(angle)) * 1000)
            limited = self._sdk._CalJointSDKLimit(target, f"j{i}")
            joints.append(math.radians(limited / 1000))
        width = self._sdk._CalGripperSDKLimit(round(float(action[6]) * 1_000_000), 0)
        return [*joints, width / 1_000_000]
