"""单独回位 P02 六轴。仅连接一台 P02，先按项目说明打开 1 Mbit/s 普通模式 CAN。

python restore_home.py --check      只读检查 3 秒内的关节稳定性和控制器到位状态
python restore_home.py --mode-only  已使能时输入 MODE，仅请求 CAN MOVE J，不发关节目标
python restore_home.py              先只读等待最多 30 秒，满足条件后现场输入 HOME 回位

无需起点接近初始位。关节静止但控制器仍报未到位时只观察，不使能、不切模式。
直接执行一次 MOVE J，没有避障规划。退出不会自动失能或关闭 CAN 接口。
切换控制模式可能引起运动。程序不会执行复位、解除急停或继续旧轨迹。
"""

from __future__ import annotations

import argparse
import struct
import sys
import time
from dataclasses import replace
from subprocess import SubprocessError

import numpy as np
from can import CanError
from lerobot.cameras.realsense.rgbd_stream import HostClock
from lerobot.robots.piper.control_bus import ControlBus
from lerobot.robots.piper.follower import PiperFollower, _encode
from lerobot.robots.piper.stream import Cycle

HOME_MDEG = (-300, 0, -600, -3800, 12600, 0)
HOME_DEG = np.asarray(HOME_MDEG) / 1000
SPEED_PERCENT = 10
ARRIVAL_DEG = 1.0
START_CHANGE_DEG = 0.5
START_WAIT_S = 30
MOVE_TIMEOUT_S = 60
MODE_TIMEOUT_NS = 2_000_000_000
MODE_RETRY_NS = 250_000_000
MAX_MODE_REQUESTS = 3
MODE_FRAME = (0x151, bytes.fromhex("01010a0000000000"))
START_MODES = {(0, 0), (0, 1), (1, 1)}  # 待机 MOVE P/J 或 CAN MOVE J


def commands() -> list[tuple[int, bytes]]:
    """用 SDK V3 在内存编码，校验完所有帧才允许发送。"""

    def encode(sdk) -> None:
        sdk.EnableArm(7)
        sdk.MotionCtrl_2(
            ctrl_mode=1, move_mode=1, move_spd_rate_ctrl=SPEED_PERCENT, is_mit_mode=0
        )
        sdk.JointCtrl(*HOME_MDEG)
        sdk.MotionCtrl_1(track_ctrl=1)
        sdk.MotionCtrl_1(track_ctrl=6)

    frames = _encode((0x471, 0x151, 0x155, 0x156, 0x157, 0x150, 0x150), encode)
    if (
        frames[0][1] != bytes.fromhex("0702000000000000")
        or frames[1] != MODE_FRAME
        or struct.unpack(">6i", b"".join(d for _, d in frames[2:5])) != HOME_MDEG
        or [d for _, d in frames[5:]] != [bytes([0, k]) + bytes(6) for k in (1, 6)]
    ):
        raise RuntimeError("SDK 编码或限位改变了回位指令，已取消")
    return frames


def joint_feedback(sample: Cycle) -> Cycle:
    # 本程序只控制关节。闭合时允许 P02 开度读数低至 -2 mm，保留总线原始样本。
    if (
        not sample.target
        and sample.reason == "width_below_tolerance"
        and sample.raw_width is not None
        and -0.002 <= sample.raw_width < 0
    ):
        return replace(sample, raw_width=0.0, reason="")
    return sample


def angles(q: np.ndarray) -> str:
    return "[" + ", ".join(f"{v:.3f}" for v in q) + "]°"


def describe(status: bytes, enabled: bool) -> str:
    control = {0: "待机", 1: "CAN"}.get(status[0], f"控制模式 {status[0]}")
    motion = {0: "MOVE P", 1: "MOVE J"}.get(status[2], f"运动模式 {status[2]}")
    arrival = {0: "已到位", 1: "未到位"}.get(status[4], f"未知到位状态 {status[4]}")
    drives = "六轴已使能" if enabled else "六轴未全部使能"
    return f"{control} / {motion} / {arrival} / {drives}    0x2A1={status.hex(' ')}"


def check_origin(q: np.ndarray, origin: np.ndarray) -> None:
    # 仅比较现场确认前后的起点，不限制起点到目标的距离。
    if np.max(np.abs(q - origin)) > START_CHANGE_DEG:
        raise RuntimeError(f"起点已变化，请重新核对路径。当前 {angles(q)}")


def check_start_now(bus: ControlBus, origin: np.ndarray) -> None:
    """在链路检查之后、实际发帧之前再核对一次起点。"""
    samples = [joint_feedback(s) for s in bus.snapshot()]
    q, reason = PiperFollower.stationary_window(samples)
    if q is None:
        raise RuntimeError(f"发指令前未确认停稳，{reason}")
    check_origin(q, origin)


def wait_still(
    bus: ControlBus,
    *,
    dispatch_ns: int | None = None,
    startup_timeout_s: int | None = None,
) -> np.ndarray:
    """独立判断关节停稳和控制器到位。仅在两者连续满足 200 ms 时返回。"""
    moving = dispatch_ns is not None
    start = time.monotonic_ns()
    timeout_s = MOVE_TIMEOUT_S if moving else (startup_timeout_s or 3)
    deadline = start + timeout_s * 1_000_000_000
    report_at = start + (1_000_000_000 if moving else 250_000_000)
    reported_still = False
    reason = "尚无完整反馈"
    while time.monotonic_ns() < deadline:
        status, enabled, arrived, lost = bus.review_status()
        if dispatch_ns is not None and (
            not enabled or status[0] != 1 or status[2] != 1 or lost >= dispatch_ns
        ):
            raise RuntimeError("回位途中丢失使能或 CAN MOVE J 模式")
        if status[4] not in (0, 1):
            raise RuntimeError(f"未知到位状态 {status.hex()}")
        samples = [joint_feedback(s) for s in bus.snapshot()]
        latest = samples[-1]
        if latest.reason or latest.q is None:
            raise RuntimeError(f"关节反馈不可用 {latest.reason}")
        now = time.monotonic_ns()
        if moving and now >= report_at:
            print("当前", angles(np.rad2deg(latest.q)), flush=True)
            report_at = now + 1_000_000_000

        # 0x2A1 的运动状态描述上个目标。即使它是 01，也独立检查实测速度和角度。
        q, unstable = PiperFollower.stationary_window(samples, start)
        if q is None:
            reason = f"关节未确认停稳，{unstable}"
        elif status[4] != 0 or not arrived:
            reason = "关节已停稳，但控制器未确认到位，无法确认旧规划已结束"
        elif (
            arrived > start
            and PiperFollower.stationary_window(samples, arrived)[0] is None
        ):
            reason = "等待到位和停稳连续保持 200 ms"
        elif moving and any(
            np.max(np.abs(np.rad2deg(s.q) - HOME_DEG)) > ARRIVAL_DEG
            for s in samples
            if s.ns >= latest.ns - 200_000_000
        ):
            reason = f"反馈与目标相差超过 {ARRIVAL_DEG:g}°，当前 {angles(q)}"
        else:
            return q

        if startup_timeout_s is not None and (
            now >= report_at or (q is not None and not reported_still)
        ):
            current = np.rad2deg(latest.q)
            print(f"只读等待，{reason}。{describe(status, enabled)}", flush=True)
            print(
                f"当前 {angles(current)}，到初始位变化 {angles(HOME_DEG - current)}",
                flush=True,
            )
            report_at = now + 5_000_000_000
            reported_still = q is not None
        time.sleep(0.005)
    if startup_timeout_s is not None:
        raise TimeoutError(
            f"只读等待 {timeout_s} 秒超时，{reason}。未发送指令，请按现场规程接管。"
        )
    raise TimeoutError(f"未确认到位并停稳，{reason}")


def enable_once(bus: ControlBus, frame: tuple[int, bytes], origin: np.ndarray) -> None:
    """使能只请求一次，等待六个驱动器分别更新状态。"""
    bus.check_link()
    check_start_now(bus, origin)
    status, enabled = bus.status()
    if status[4] or enabled:
        raise RuntimeError("到位或使能状态发生变化")
    bus.send(*frame)
    sent = time.monotonic_ns()
    while time.monotonic_ns() - sent < 2_000_000_000:
        status, fresh_enabled = bus.status(since=sent)
        if status[4]:
            raise RuntimeError("准备阶段失去到位标志")
        if fresh_enabled:
            check_origin(wait_still(bus), origin)
            return
        time.sleep(0.005)
    raise TimeoutError(f"未确认六轴使能，未发送关节目标。{describe(*bus.status())}")


def require_can(bus: ControlBus, since: int) -> None:
    """即使当前已恢复，也拒绝在确认后曾丢失控制的情况下下发新目标。"""
    status, enabled, arrived, lost = bus.review_status()
    if (
        not enabled
        or status[0] != 1
        or status[2] != 1
        or status[4]
        or not arrived
        or arrived > since
        or lost >= since
    ):
        raise RuntimeError(
            f"未保持 CAN MOVE J、使能和到位状态。{describe(status, enabled)}"
        )


def request_move_j(
    bus: ControlBus, frame: tuple[int, bytes], origin: np.ndarray
) -> int:
    """仅在原地持续待机时有限重发 0x151。任何关节指令均在确认之后发送。"""
    if frame != MODE_FRAME:
        raise ValueError("只允许请求 10% CAN MOVE J")
    bus.check_link()
    check_start_now(bus, origin)
    initial, enabled, arrived, _ = bus.review_status()
    if (
        not enabled
        or not arrived
        or initial[4]
        or (initial[0], initial[2]) not in START_MODES
    ):
        raise RuntimeError(f"不允许从当前状态切换。{describe(initial, enabled)}")

    # 已在 CAN 模式时也要设置速度。只要见过 CAN，就不再重试待机切换。
    entered = time.monotonic_ns() if initial[0] == 1 else None
    bus.send(*frame)
    sent = time.monotonic_ns()
    deadline = sent + MODE_TIMEOUT_NS
    attempts = 1
    while time.monotonic_ns() < deadline:
        status, enabled, arrival_start, lost = bus.review_status()
        if not enabled or status[4] or arrival_start != arrived:
            raise RuntimeError(
                f"模式切换时使能或到位状态改变。{describe(status, enabled)}"
            )
        check_start_now(bus, origin)
        now = time.monotonic_ns()
        if entered is not None and (lost >= entered or status[0] != 1):
            raise RuntimeError(
                f"已丢失 CAN 控制，取消回位。{describe(status, enabled)}"
            )
        if status[0] == status[2] == 1:
            if entered is None:
                entered = now
            # 要求模式帧之后的新状态及六轴使能反馈，不能使用请求前缓存。
            if bus.status(since=sent) == (status, True):
                check_origin(wait_still(bus), origin)
                require_can(bus, entered)
                print(f"已确认 CAN MOVE J，模式请求共 {attempts} 次。")
                return entered
        elif status != initial:
            raise RuntimeError(f"出现意外控制器状态。{describe(status, enabled)}")
        elif attempts < MAX_MODE_REQUESTS and now - sent >= MODE_RETRY_NS:
            # 必须有请求后新采集的连续 200 ms 停稳反馈。任何失效都不能靠重发绕过。
            samples = [joint_feedback(s) for s in bus.snapshot() if s.ns >= sent]
            q, _ = PiperFollower.stationary_window(samples, sent)
            if q is not None:
                check_origin(q, origin)
                bus.check_link()
                check_start_now(bus, origin)
                current, fresh, arrival_start, _ = bus.review_status(since=sent)
                if (
                    current == initial
                    and current[0] == 0
                    and fresh
                    and arrival_start == arrived
                    and time.monotonic_ns() < deadline
                ):
                    bus.send(*frame)
                    sent = time.monotonic_ns()
                    attempts += 1
                    print(
                        f"仍在待机，仅重发模式请求（{attempts}/{MAX_MODE_REQUESTS}）。"
                    )
        time.sleep(0.005)

    bus.check_link()
    raise TimeoutError(
        f"2 秒内未确认 CAN MOVE J，模式请求共 {attempts} 次。{describe(*bus.status())}\n"
        "未发送关节目标。请按设备规程接管并核对控制器，勿继续盲试或直接断电。"
    )


def restore(bus: ControlBus, *, check_only: bool, mode_only: bool = False) -> None:
    print("初始状态", describe(*bus.status()))
    timeout_s = 3 if check_only or mode_only else START_WAIT_S
    origin = wait_still(bus, startup_timeout_s=timeout_s)
    status, enabled, arrived, _ = bus.review_status()
    if status[4] or not arrived:
        raise RuntimeError("起点复核时失去到位标志，未发送指令")
    print("关节已停稳", describe(status, enabled))
    print("当前", angles(origin))
    if not mode_only:
        print("目标", angles(HOME_DEG), f"MOVE J 速度 {SPEED_PERCENT}%")
        print("变化", angles(HOME_DEG - origin))
    if check_only:
        return
    if (status[0], status[2]) not in START_MODES:
        raise RuntimeError(f"不允许从当前状态切换。{describe(status, enabled)}")
    if mode_only and not enabled:
        raise RuntimeError("仅切换模式需要六轴均已使能，本次不发送指令")
    if not sys.stdin.isatty():
        raise PermissionError("需要现场终端确认，禁止管道输入")
    frames = commands()
    print("仅接 P02，确保空载、路径与支架无干涉、人员撤离、独立急停和恢复措施就绪。")
    print("切换控制模式可能引起运动。无避障。Ctrl+C 不能代替急停。")
    if mode_only:
        print("仅请求 10% CAN MOVE J，不使能、不发送关节目标。")
    else:
        print("确认后必要时会使能六轴，成功切换后直接回位。")
    confirm = "MODE" if mode_only else "HOME"
    if input(f"输入 {confirm} 执行，其他输入取消 > ").strip() != confirm:
        print("已取消，未发送指令。")
        return

    check_origin(wait_still(bus), origin)
    if bus.review_status()[:3] != (status, enabled, arrived):
        raise RuntimeError("确认期间控制器状态发生变化，已取消")
    if not enabled:
        enable_once(bus, frames[0], origin)
    entered = request_move_j(bus, frames[1], origin)
    bus.check_link()
    check_start_now(bus, origin)
    require_can(bus, entered)
    if mode_only:
        print("模式核对结束，未发送关节目标。", describe(*bus.status()))
        return
    dispatch = time.monotonic_ns()
    attempted = False
    try:
        for key, data in frames[2:5]:
            current, enabled, _, lost = bus.review_status()
            if not enabled or current[0] != 1 or current[2] != 1 or lost >= dispatch:
                raise RuntimeError("下发时失去 CAN MOVE J 或六轴使能")
            if time.monotonic_ns() - dispatch >= 100_000_000:
                raise TimeoutError("关节指令组发送超时")
            attempted = True
            bus.send(key, data)
        actual = wait_still(bus, dispatch_ns=dispatch)
    except (Exception, KeyboardInterrupt):
        if not attempted:
            raise
        print("回位未确认，请在运动范围外按现场规程接管。", file=sys.stderr)
        try:
            for frame in frames[5:]:
                bus.send(*frame)
            print("已请求暂停并终止规划，不能保证机械臂已停止。", file=sys.stderr)
        except (RuntimeError, OSError, CanError) as exc:
            print(f"停止请求未完整发送，{exc}", file=sys.stderr)
        raise
    bus.check_link()
    print("已到位并停稳，实际", angles(actual))
    print(f"最大关节误差 {np.max(np.abs(actual - HOME_DEG)):.3f}°")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--interface", default="can0", help="已开启的单臂 CAN 接口，默认 can0"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true", help="只读检查，不使能也不回位")
    group.add_argument(
        "--mode-only", action="store_true", help="仅请求 10%% CAN MOVE J，可能引起运动"
    )
    args = parser.parse_args()
    bus = ControlBus(args.interface, HostClock.now().offset)
    try:
        with bus:
            restore(bus, check_only=args.check, mode_only=args.mode_only)
    except (KeyboardInterrupt, EOFError):
        print("操作中断。", file=sys.stderr)
        return 130
    except (RuntimeError, OSError, ValueError, CanError, SubprocessError) as exc:
        print(f"回位程序退出，{exc}", file=sys.stderr)
        if exc.__cause__:
            print(exc.__cause__, file=sys.stderr)
        return 1
    finally:
        if bus.sent:
            print("程序不会自动失能，请保持在运行范围外，按现场规程接管。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
