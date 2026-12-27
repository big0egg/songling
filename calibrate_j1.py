"""P02 单关节对零。仅使用已开启的 1 Mbit/s 普通模式单臂 CAN 接口。

python calibrate_j1.py                        只读检查六轴
python calibrate_j1.py --calibrate --joint 3  仅校准 J3，关节编号可选 1 至 6

每次只校准一个关节。人工对齐物理零位后，将该位置写为零点，不执行运动回位。
只允许按适用的设备维修规程操作。失能前须可靠支撑机械臂，其他轴可能仍有驱动力。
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
from lerobot.robots.piper.stream import Cycle

JOINTS = range(1, 7)
TOLERANCE_DEG = 0.1


@dataclass(frozen=True)
class Joint:
    """电机编号从 1 开始，反馈数组下标从 0 开始。禁止全轴编号。"""

    number: int

    def __post_init__(self) -> None:
        if type(self.number) is not int or self.number not in JOINTS:
            raise ValueError("只允许单个关节编号 1 至 6")

    def __str__(self) -> str:
        return f"J{self.number}"

    @property
    def index(self) -> int:
        return self.number - 1

    @property
    def disable(self) -> tuple[int, bytes]:
        return 0x471, bytes((self.number, 0x01, 0, 0, 0, 0, 0, 0))

    @property
    def zero(self) -> tuple[int, bytes]:
        return 0x475, bytes((self.number, 0xAE, 0, 0x01, 0xF4, 0, 0, 0))

    def check_encoding(self) -> None:
        """SDK 只在内存中编码。加速度修改和清错标志均为零。"""

        def encode(sdk):
            sdk.DisableArm(self.number)
            sdk.JointConfig(self.number, 0xAE)

        if _encode((0x471, 0x475), encode) != [self.disable, self.zero]:
            raise RuntimeError(f"松灵 SDK 的 {self} 指令编码与预期不符")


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
        print("关节角度", "  ".join(f"J{i} {x:+.3f}°" for i, x in enumerate(self.q, 1)))


class CalibrationBus(ControlBus):
    """保留项目的单臂链路、驱动故障、外部指令和时效检查。"""

    def __init__(self, interface: str, joint: int | None = None):
        self._joint = Joint(joint) if joint is not None else None
        super().__init__(interface, HostClock.now().offset)
        self.disable_ns = self.zero_ns = self.ack_ns = 0
        self.guarded: tuple[bool | None, ...] | None = None
        self._reference: np.ndarray | None = None
        self._guard_since = 0

    @property
    def joint(self) -> Joint:
        if self._joint is None:
            raise RuntimeError("只读模式禁止校零和失能")
        return self._joint

    def guard(self, initial: State) -> None:
        self.joint.check_encoding()
        self.guarded = initial.enabled
        self._reference = initial.q.copy()
        self._guard_since = time.monotonic_ns()

    def snapshot(self) -> list[Cycle]:
        samples = super().snapshot()
        if self._reference is not None:
            # 也检查两次轮询之间的反馈，避免其他轴移动后又回到原位而漏检。
            new = [
                s.q for s in samples if s.ns >= self._guard_since and s.q is not None
            ]
            if new:
                delta = np.abs(np.rad2deg(new) - self._reference)
                delta[:, self.joint.index] = 0
                bad = np.flatnonzero(
                    (~np.isfinite(delta) | (delta > TOLERANCE_DEG)).any(axis=0)
                )
                if bad.size:
                    raise RuntimeError(
                        f"校准 {self.joint} 时 J{bad[0] + 1} 位置异常，停止操作"
                    )
                self._guard_since = samples[-1].ns + 1
        return samples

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
        joint = self.joint
        _, flags, _ = self.drives()
        if self._reference is None or flags != self.guarded:
            raise RuntimeError("使能状态未核实")
        if (
            (key, data) == joint.disable
            and flags[joint.index]
            and not self.disable_ns
            and not self.zero_ns
        ):
            self.guarded = tuple(
                None if i == joint.index else flag for i, flag in enumerate(flags)
            )
            self.disable_ns = time.monotonic_ns()
        elif (key, data) == joint.zero and not flags[joint.index] and not self.zero_ns:
            self.zero_ns = time.monotonic_ns()
        else:
            raise RuntimeError("禁止此指令或重复发送")
        super().send(key, data)


def stable(
    bus: CalibrationBus, *, after_disable: bool = False, after_zero: bool = False
) -> State:
    """只接受进入本步骤之后连续 200 ms 的新鲜静止反馈。"""
    start = since = time.monotonic_ns()
    reason = "缺少新反馈"
    while time.monotonic_ns() - start < 3_000_000_000:
        status, flags, oldest = bus.drives()
        samples = bus.snapshot()
        since = max(since, bus.ack_ns)
        if after_zero and not bus.ack_ns:
            reason = "未收到本次校零成功应答 0x476 / 75 01"
        elif (after_disable or after_zero) and flags[bus.joint.index]:
            since = time.monotonic_ns()
            reason = f"{bus.joint} 仍报告使能"
        elif oldest > since:
            angles, reason = PiperFollower.stationary_window(samples, since)
            if angles is not None:
                if not after_zero or all(
                    abs(np.rad2deg(s.q[bus.joint.index])) <= TOLERANCE_DEG
                    for s in reversed(samples)
                    if s.ns >= samples[-1].ns - 200_000_000
                ):
                    return State(status, flags, angles)
                reason = (
                    f"写入后 {bus.joint} 未稳定在 ±{TOLERANCE_DEG}° 内，"
                    f"最新 {angles[bus.joint.index]:+.3f}°"
                )
        time.sleep(0.005)
    raise TimeoutError(f"未通过停稳复核，{reason}")


def confirm(bus: CalibrationBus, token: str) -> bool:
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


def recheck(bus: CalibrationBus, before: State) -> None:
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


def check_others(joint: Joint, before: State, after: State) -> None:
    for i in range(6):
        if i == joint.index:
            continue
        if after.enabled[i] != before.enabled[i]:
            raise RuntimeError(f"J{i + 1} 使能状态意外改变")
        if abs(after.q[i] - before.q[i]) > TOLERANCE_DEG:
            raise RuntimeError(f"校准 {joint} 时 J{i + 1} 位置发生变化，停止操作")


def calibrate(bus: CalibrationBus, initial: State) -> None:
    joint = bus.joint
    i = joint.index
    bus.guard(initial)
    print(f"本次仅校准 {joint}，当前角度 {initial.q[i]:+.3f}°。")
    print(
        "仅接 P02，退出其他控制程序。须已核实空载、可靠机械支撑、停机防护和维修规程。"
    )
    print(
        "失能后关节可能失去保持力并下落，其他轴可能仍使能。无法防止意外运动时请取消。"
    )
    if initial.enabled[i]:
        print(f"人员先撤离。下一步仅请求 {joint} 失能。")
        if not confirm(bus, f"DISABLE {joint}"):
            return
        recheck(bus, initial)
        bus.send(*joint.disable)

    off = stable(bus, after_disable=True)
    check_others(joint, initial, off)
    bus.guarded = off.enabled
    bus.check_link()
    off.show()
    print(f"已收到 {joint} 失能反馈。此反馈不能代替现场安全隔离。")
    print(f"仅按厂家适用的维修规程核对 {joint} 物理刻度。不能凭估算偏差对零。")
    print("完成对齐、手和工具撤离后再确认。这一步只读角度。")
    if not confirm(bus, f"ALIGNED {joint}"):
        return
    aligned = stable(bus, after_disable=True)
    aligned.show()
    check_others(joint, off, aligned)
    if abs(aligned.q[i]) <= TOLERANCE_DEG:
        print(f"{joint} 反馈已在 ±{TOLERANCE_DEG}° 内，未写入零点。")
        return
    print(
        f"将把当前 {joint} {aligned.q[i]:+.3f}° 定为 0°。这会改变关节参考，无法自动撤销。"
    )
    print("仅在确认刻度正确、确需重标且人员已撤离时继续。")
    if not confirm(bus, f"ZERO {joint}"):
        return
    recheck(bus, aligned)
    bus.send(*joint.zero)
    result = stable(bus, after_zero=True)
    bus.check_link()
    result.show()
    check_others(joint, aligned, result)
    print(
        f"已收到校零成功应答。{joint} {aligned.q[i]:+.3f}° → {result.q[i]:+.3f}°，反馈仍失能。"
    )
    print("仅验证本次反馈，物理零位及再次上电后的保持情况仍需独立复核。")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("--interface", default="can0")
    parser.add_argument("--calibrate", action="store_true", help="进入现场分步校零流程")
    parser.add_argument(
        "--joint",
        type=int,
        choices=JOINTS,
        action="append",
        help="与 --calibrate 一起使用，必须且只能指定一个关节编号",
    )
    args = parser.parse_args()
    if args.calibrate and (not args.joint or len(args.joint) != 1):
        parser.error("校零必须且只能指定一次 --joint，关节编号为 1 至 6")
    if args.joint and not args.calibrate:
        parser.error("--joint 仅用于 --calibrate。只读检查请省略这两个参数")
    if args.calibrate and not sys.stdin.isatty():
        parser.error("校零需要现场交互终端，禁止管道输入")
    bus = CalibrationBus(args.interface, args.joint[0] if args.calibrate else None)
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
            print(f"{bus.joint} 可能已写入零点，请勿直接重试。", file=sys.stderr)
        if bus.disable_ns or bus.zero_ns:
            print("程序不会重新使能。请按现场规程接管并核对各轴状态。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
