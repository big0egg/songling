"""P02 单关节对零。仅使用已开启的 1 Mbit/s 普通模式单臂 CAN 接口。

python calibrate_j1.py              只读检查
python calibrate_j1.py --calibrate  分步确认失能 J1、人工对齐、写入 J1 零点

只允许按适用的设备维修规程操作。J1 失能不能隔离整臂，其他轴可能仍有驱动力。
程序不使能、不发运动目标、不改模式、不重试写入。退出不会恢复原来的使能状态。
"""

from __future__ import annotations

import argparse
import select
import sys
import termios
import time
from dataclasses import dataclass
from subprocess import SubprocessError

import can
import numpy as np
from lerobot.cameras.realsense.rgbd_stream import HostClock
from lerobot.robots.piper.control_bus import ControlBus
from lerobot.robots.piper.follower import PiperFollower, _encode

DISABLE = (0x471, bytes.fromhex("01 01 00 00 00 00 00 00"))
ZERO = (0x475, bytes.fromhex("01 ae 00 01 f4 00 00 00"))
TOLERANCE_DEG = 0.1


def check_encoding() -> None:
    """SDK 只在内存中编码。加速度修改和清错标志均为零。"""

    def encode(sdk):
        sdk.DisableArm(1)
        sdk.JointConfig(1, 0xAE)

    if _encode((0x471, 0x475), encode) != [DISABLE, ZERO]:
        raise RuntimeError("松灵 SDK 的 J1 指令编码与预期不符")


@dataclass(frozen=True)
class State:
    status: bytes
    enabled: tuple[bool, ...]
    q: np.ndarray  # degrees

    def show(self) -> None:
        print(
            "使能反馈",
            "  ".join(
                f"J{i} {'开' if flag else '关'}"
                for i, flag in enumerate(self.enabled, 1)
            ),
        )
        print("关节角度", "  ".join(f"{x:+.3f}°" for x in self.q))


class J1Bus(ControlBus):
    """保留项目的单臂链路、驱动故障、外部指令和时效检查。"""

    def __init__(self, interface: str):
        super().__init__(interface, HostClock.now().offset)
        self.disable_ns = self.zero_ns = self.ack_ns = 0
        self.guarded: tuple[bool | None, ...] | None = None

    def _inspect(self, frame: can.Message) -> None:
        key = frame.arbitration_id
        if key == 0x476 and frame.data[:1] == b"\x75":
            ns = self.decoder._time(frame)
            if (
                not frame.is_rx
                or frame.dlc != 8
                or len(frame.data) != 8
                or not self.zero_ns
                or self.ack_ns
                or not 0 <= ns - self.zero_ns <= 2_000_000_000
                or frame.data[1] != 1
            ):
                raise RuntimeError(f"校零应答无效或失败 0x476={frame.data.hex(' ')}")
            self.ack_ns = ns
            return
        super()._inspect(frame)
        guard = self.guarded
        if guard is not None and 0x261 <= key <= 0x266:
            i = key - 0x261
            if guard[i] is not None and bool(frame.data[5] & 0x40) != guard[i]:
                raise RuntimeError(f"J{i + 1} 使能状态意外改变")

    def drives(self) -> tuple[bytes, tuple[bool, ...], int]:
        self._check_reader()
        with self._lock:
            motors = [self._motors[k] for k in range(0x261, 0x267)]
            status = self._status
            stamps = [self._status_ns, *(ns for ns, _ in motors)]
        now = time.monotonic_ns()
        if min(stamps) <= now - 100_000_000 or max(stamps) > now + 1_000_000:
            raise RuntimeError("驱动或控制器反馈过期")
        if status[2] not in (0, 1) or status[4] != 0:
            raise RuntimeError(f"控制器未到位或运动模式异常 0x2A1={status.hex(' ')}")
        return status, tuple(flag for _, flag in motors), min(stamps)

    def send(self, key: int, data: bytes) -> None:
        """仅在此处提交帧。即使发送结果不确定，也不再次写入。"""
        _, flags, _ = self.drives()
        if flags != self.guarded:
            raise RuntimeError("使能状态未核实")
        if (
            (key, data) == DISABLE
            and flags[0]
            and not self.disable_ns
            and not self.zero_ns
        ):
            self.guarded = (None, *flags[1:])  # 只允许 J1 的使能位变化
            self.disable_ns = time.monotonic_ns()
        elif (key, data) == ZERO and not flags[0] and not self.zero_ns:
            self.zero_ns = time.monotonic_ns()
        else:
            raise RuntimeError("禁止此指令或重复发送")
        super().send(key, data)


def stable(
    bus: J1Bus, *, after_disable: bool = False, after_zero: bool = False
) -> State:
    """只接受进入本步骤之后连续 200 ms 的新鲜静止反馈。"""
    start = since = time.monotonic_ns()
    reason = "缺少新反馈"
    while time.monotonic_ns() - start < 3_000_000_000:
        status, flags, oldest = bus.drives()
        since = max(since, bus.ack_ns)
        if after_zero and not bus.ack_ns:
            reason = "未收到本次校零成功应答 0x476 / 75 01"
        elif (after_disable or after_zero) and flags[0]:
            since = time.monotonic_ns()
            reason = "J1 仍报告使能"
        elif oldest > since:
            samples = bus.snapshot()
            angles, reason = PiperFollower.stationary_window(samples, since)
            if angles is not None:
                if not after_zero or all(
                    abs(np.rad2deg(s.q[0])) <= TOLERANCE_DEG
                    for s in reversed(samples)
                    if s.ns >= samples[-1].ns - 200_000_000
                ):
                    return State(status, flags, angles)
                reason = f"写入后 J1 未稳定在 ±0.1° 内，最新 {angles[0]:+.3f}°"
        time.sleep(0.005)
    raise TimeoutError(f"未通过停稳复核，{reason}")


def confirm(bus: J1Bus, token: str) -> bool:
    """不接受预先粘贴的后续确认词。等待人工操作时持续检查接收线程。"""
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    print(f"输入 {token} 继续，其他输入取消 > ", end="", flush=True)
    while not select.select([sys.stdin], [], [], 0.05)[0]:
        bus.snapshot()
        bus.drives()
    if sys.stdin.readline().strip() != token:
        print("已取消，后续指令不会发送。")
        return False
    return True


def recheck(bus: J1Bus, before: State) -> None:
    now = stable(bus)
    bus.check_link()
    status, enabled, _ = bus.drives()
    if (status, enabled) != (
        before.status,
        before.enabled,
    ) or now.status != before.status:
        raise RuntimeError("确认期间控制器状态改变")
    sample = bus.snapshot()[-1]
    if sample.reason or sample.q is None or not np.isfinite(sample.q).all():
        raise RuntimeError("发送前关节反馈不完整")
    if (
        np.max(np.abs(np.array([now.q, np.rad2deg(sample.q)]) - before.q))
        > TOLERANCE_DEG
    ):
        raise RuntimeError("与确认时的姿态相差超过 0.1°，取消操作")


def calibrate(bus: J1Bus, initial: State) -> None:
    check_encoding()
    bus.guarded = initial.enabled
    print(
        "仅接 P02，退出其他控制程序。须已核实空载、可靠机械支撑、停机防护和维修规程。"
    )
    print("单轴失能不等于整臂断能。其他轴可能仍使能，若无法防止意外运动，请取消。")
    if initial.enabled[0]:
        print("人员先撤离。下一步仅请求 J1 失能，可能失去保持力。")
        if not confirm(bus, "DISABLE J1"):
            return
        recheck(bus, initial)
        bus.send(*DISABLE)

    off = stable(bus, after_disable=True)
    if off.enabled[1:] != initial.enabled[1:]:
        raise RuntimeError("其他关节的使能状态改变")
    bus.guarded = off.enabled
    bus.check_link()
    off.show()
    print("已收到 J1 失能反馈。此反馈不能代替现场安全隔离。")
    print("仅按厂家适用的维修规程核对 J1 物理刻度。不能凭估算偏差对零。")
    print("完成对齐、手和工具撤离后再确认。这一步只读角度。")
    if not confirm(bus, "ALIGNED"):
        return
    aligned = stable(bus, after_disable=True)
    aligned.show()
    if np.max(np.abs(aligned.q[1:] - off.q[1:])) > TOLERANCE_DEG:
        raise RuntimeError("对齐期间 J2–J6 位置发生变化，取消校零")
    if abs(aligned.q[0]) <= TOLERANCE_DEG:
        print("J1 反馈已在 ±0.1° 内，未写入零点。")
        return
    print(f"将把当前 J1 {aligned.q[0]:+.3f}° 定为 0°。这会改变关节参考，无法自动撤销。")
    print("仅在确认刻度正确、确需重标且人员已撤离时继续。")
    if not confirm(bus, "ZERO J1"):
        return
    recheck(bus, aligned)
    bus.send(*ZERO)
    result = stable(bus, after_zero=True)
    bus.check_link()
    result.show()
    if np.max(np.abs(result.q[1:] - aligned.q[1:])) > TOLERANCE_DEG:
        raise RuntimeError("写入后其他轴位置异常，请按维修规程核查")
    print(
        f"已收到校零成功应答。J1 {aligned.q[0]:+.3f}° → {result.q[0]:+.3f}°，反馈仍失能。"
    )
    print("仅验证本次反馈，物理零位及再次上电后的保持情况仍需独立复核。")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--interface", default="can0")
    parser.add_argument("--calibrate", action="store_true", help="进入现场分步校零流程")
    args = parser.parse_args()
    if args.calibrate and not sys.stdin.isatty():
        parser.error("校零需要现场交互终端，禁止管道输入")
    bus = J1Bus(args.interface)
    finished = False
    try:
        with bus:
            initial = stable(bus)
            initial.show()
            if args.calibrate:
                calibrate(bus, initial)
            else:
                print("只读检查完成。反馈角度不能证明物理零位正确。")
        finished = True
    except (KeyboardInterrupt, EOFError):
        print("\n操作中断。", file=sys.stderr)
        return 130
    except (
        RuntimeError,
        OSError,
        ValueError,
        can.CanError,
        SubprocessError,
        termios.error,
    ) as exc:
        print(f"已停止，{exc}", file=sys.stderr)
        if exc.__cause__:
            print(exc.__cause__, file=sys.stderr)
        return 1
    finally:
        if bus.zero_ns and not finished:
            print("可能已写入零点，请勿直接重试。", file=sys.stderr)
        if bus.disable_ns or bus.zero_ns:
            print("程序不会重新使能。请按现场规程接管并核对各轴状态。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
