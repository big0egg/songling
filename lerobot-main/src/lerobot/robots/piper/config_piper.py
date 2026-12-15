from dataclasses import dataclass
from math import isfinite

from ..config import RobotConfig


@RobotConfig.register_subclass("piper")
@dataclass(kw_only=True)
class PiperConfig(RobotConfig):
    mode: str = "mock"
    sdk_interface: str = "V3"
    max_skew_ms: float = 10.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mode != "mock":
            raise ValueError("PiPER v0.1 is offline only. No CAN or real robot mode is available.")
        if self.sdk_interface != "V3" or not isfinite(self.max_skew_ms) or self.max_skew_ms <= 0:
            raise ValueError("expected interface V3 and a positive synchronization tolerance")
