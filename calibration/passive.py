"""Read-only P02 feedback for static snapshots. No CAN setup, bus or control connection."""

import io
import json
import re
import subprocess

import numpy as np

if __package__:
    from . import solve as cal
else:
    import solve as cal


def read_link(interface: str) -> dict:
    """Inspect the existing SocketCAN interface without changing its state."""
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,14}", interface):
        raise ValueError("无效的 CAN 接口名")
    result = subprocess.run(
        ["ip", "-details", "-statistics", "-json", "link", "show", "dev", interface],
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    )
    (link,) = json.loads(result.stdout)
    info = link["linkinfo"]["info_data"]
    if (
        link["ifname"] != interface
        or link["link_type"] != "can"
        or "UP" not in link["flags"]
        or info.get("ctrlmode") != ["LISTEN-ONLY"]
        or info.get("bittiming", {}).get("bitrate") != 1_000_000
        or info.get("state") != "ERROR-ACTIVE"
    ):
        raise RuntimeError(
            "需要已开启、ERROR-ACTIVE、1 Mbit/s 且处于 LISTEN-ONLY 的 CAN 接口"
        )
    return link


def check_link(before: dict, after: dict) -> int:
    if (
        before["ifindex"] != after["ifindex"]
        or before["stats64"]["tx"] != after["stats64"]["tx"]
    ):
        raise RuntimeError("CAN 接口标识或 TX 计数发生变化，停止本批采集")
    a, b = before["stats64"]["rx"], after["stats64"]["rx"]
    if any(a[k] != b[k] for k in ("errors", "dropped")):
        raise RuntimeError("CAN 接收错误或丢帧计数发生变化")
    return after["stats64"]["tx"]["packets"] - before["stats64"]["tx"]["packets"]


def listen(interface: str) -> str:
    p = subprocess.run(
        [
            "timeout",
            "--signal=INT",
            "--kill-after=2",
            "1",
            "candump",
            "-L",
            "-d",
            interface,
        ],
        capture_output=True,
        text=True,
        timeout=6,
        check=False,
    )
    if p.returncode != 124 or p.stderr:
        raise RuntimeError(f"candump 异常退出 {p.returncode} {p.stderr.strip()}")
    return p.stdout


FEEDBACK_IDS = frozenset((*range(0x2A1, 0x2A9), *range(0x251, 0x257)))


def feedback_cycles(frames, interface: str):
    """Require a fresh 0x2A1 start, all 14 unique feedback frames and a span below 3 ms."""
    last = -1
    parts = {}
    for frame in frames:
        if (
            frame.channel != interface
            or not frame.is_rx
            or frame.is_extended_id
            or frame.is_remote_frame
            or frame.is_error_frame
            or frame.is_fd
            or not np.isfinite(frame.timestamp)
            or frame.timestamp < last
        ):
            raise ValueError("CAN 日志出现非标准帧、通道不符或时间回退")
        last = frame.timestamp
        key = frame.arbitration_id
        if key not in FEEDBACK_IDS:
            continue
        if key == 0x2A1:
            parts = {}
        elif not parts:
            continue
        if key in parts or frame.dlc != 8 or len(frame.data) != 8:
            parts = {}
            continue
        parts[key] = frame
        if frame.timestamp - parts[0x2A1].timestamp >= 0.003:
            parts = {}
        elif len(parts) == len(FEEDBACK_IDS):
            yield parts
            parts = {}


def end_pose(raw: np.ndarray) -> np.ndarray:
    """P02 controller XYZ in mm, fixed-axis XYZ in degrees. Returns T_B_E in metres."""
    xyz = np.deg2rad(raw[3:])
    sx, sy, sz = np.sin(xyz)
    cx, cy, cz = np.cos(xyz)
    x = [cz * cy, sz * cy, -sy]
    y = [cz * sy * sx - sz * cx, sz * sy * sx + cz * cx, cy * sx]
    return cal.transform(np.column_stack((x, y, np.cross(x, y))), raw[:3] / 1000)


def stationary_pose(
    log: str, interface: str, exposure_ns: int, received_ns: int
) -> dict:
    """Static-only pairing. Require complete P02 cycles on both sides of exposure and arrival."""
    from can import CanutilsLogReader
    from piper_sdk import C_PiperParserV3, PiperMessage_V3

    if not -10_000_000 <= received_ns - exposure_ns <= 200_000_000:
        raise ValueError("相机与主机时间不一致或图像过期")
    parser, msg = C_PiperParserV3(), PiperMessage_V3()
    times, poses = [], []
    for parts in feedback_cycles(CanutilsLogReader(io.StringIO(log)), interface):
        for part in parts.values():
            if not parser.DecodeMessage(part, msg):
                raise ValueError("P02 V3 反馈解码失败")
        stamp = round(parts[0x2A2].timestamp * 1e9)
        raw = (
            np.array(
                [
                    getattr(msg.arm_end_pose, f"{axis}_axis")
                    for axis in ("X", "Y", "Z", "RX", "RY", "RZ")
                ]
            )
            / 1000
        )
        times.append(stamp)
        poses.append(end_pose(raw))

    t = np.array(times, dtype=np.int64)
    start = min(exposure_ns, received_ns) - 150_000_000
    end = max(exposure_ns, received_ns) + 150_000_000
    if len(t) < 40 or t[0] > start or t[-1] < end:
        raise ValueError("完整反馈没有包围曝光及接收时刻，请保持静止后重采")
    lo, hi = np.searchsorted(t, start) - 1, np.searchsorted(t, end) + 1
    lo = max(0, int(lo))
    gaps = np.diff(t[lo:hi])
    i = int(np.argmin(np.abs(t - exposure_ns)))
    if (
        gaps.min() <= 0
        or gaps.max() > 15_000_000
        or abs(t[i] - exposure_ns) > 10_000_000
    ):
        raise ValueError("静止窗口内反馈有空档或时间差过大")
    mm, deg = np.max([cal.distance(poses[i], m) for m in poses[lo:hi]], axis=0)
    if mm > 1.0 or deg > 0.35:
        raise ValueError(f"末端未静止，窗口内偏移 {mm:.2f} mm / {deg:.2f} 度")
    return {
        "T_B_E": poses[i].tolist(),
        "feedback_ns": int(t[i]),
        "cycles": int(hi - lo),
        "max_motion_mm": float(mm),
        "max_motion_deg": float(deg),
    }
