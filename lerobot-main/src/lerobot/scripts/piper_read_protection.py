"""Separate P02 V3 preflight. Only the seven fixed parameter queries below can be transmitted."""

import argparse
import json
import time
from pathlib import Path

from .piper_monitor import _link


def read_parameters(bus) -> dict:
    import can
    from piper_sdk import C_PiperParserV3, PiperMessage_V3

    parser, msg = C_PiperParserV3(), PiperMessage_V3()

    def receive(deadline: float):
        frame = bus.recv(timeout=max(0.0, deadline - time.monotonic()))
        if frame is None:
            return None
        if frame.is_error_frame or frame.is_extended_id or frame.is_remote_frame:
            raise RuntimeError("unexpected CAN frame")
        if frame.arbitration_id in (*range(0x2A1, 0x2A9), 0x473, 0x47B) and frame.dlc != 8:
            raise RuntimeError("malformed P02 response")
        if 0x150 <= frame.arbitration_id <= 0x15F:
            raise RuntimeError("another controller is present")
        if frame.arbitration_id == 0x2A1 and (any(frame.data[:2]) or frame.data[3] or any(frame.data[6:])):
            raise RuntimeError("P02 must be in standby, free of errors and teaching activity")
        return frame

    end = time.monotonic() + 0.35
    seen = set()
    while time.monotonic() < end:
        frame = receive(end)
        if frame is None:
            break
        seen.add(frame.arbitration_id)
    if not set(range(0x2A1, 0x2A9)).issubset(seen):
        raise RuntimeError("missing P02 feedback, no query sent")

    def query(motor: int) -> bytes:
        if motor:
            command, answer, payload = 0x472, 0x473, bytes([motor, 1, 0, 0, 0, 0, 0, 0])
        else:
            # 0x477 parameter enquiry only. No setting, stream change, or payload update.
            command, answer, payload = 0x477, 0x47B, bytes.fromhex("02 00 00 00 03 00 00 00")
        sent_at = time.time()
        bus.send(can.Message(arbitration_id=command, data=payload, is_extended_id=False), timeout=0.2)
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline:
            reply = receive(deadline)
            if reply is None:
                break
            if reply.timestamp < sent_at or reply.arbitration_id != answer:
                continue
            if motor and reply.data[0] != motor:
                continue
            if not parser.DecodeMessage(reply, msg):
                raise RuntimeError("SDK rejected parameter reply")
            return bytes(reply.data)
        raise TimeoutError(f"no fresh {answer:#x} reply for motor {motor}")

    frames, limits, speed = [], [], []
    for motor in range(1, 7):
        frames.append(query(motor).hex())
        result = msg.arm_feedback_current_motor_angle_limit_max_spd
        limits.append([result.min_angle_limit / 10, result.max_angle_limit / 10])
        speed.append(result.max_joint_spd / 100)  # P02 S-V1.8-8 uses 0.01 rad/s per count.
    frames.append(query(0).hex())
    crash = msg.arm_crash_protection_rating_feedback
    return {
        "arm": "P02",
        "sdk_interface": "V3",
        "read_at_ns": time.time_ns(),
        "joint_deg": limits,
        "speed_rad_s": speed,
        "collision_levels": [getattr(crash, f"joint_{i}_protection_level") for i in range(1, 7)],
        "replies_hex": frames,
    }


def main() -> None:
    import can

    from lerobot.robots.piper.protection import validate_readback

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface", default="can0")
    parser.add_argument("--isolated-p02", action="store_true", required=True)
    parser.add_argument("--out", type=Path, default=Path("data/inference/p02_protection.json"))
    args = parser.parse_args()
    before = _link(args.interface, single_arm=True)
    with can.Bus(interface="socketcan", channel=args.interface) as bus:
        report = read_parameters(bus)
    after = _link(args.interface, single_arm=True)
    a, b = before["stats64"], after["stats64"]
    if (
        before["ifindex"] != after["ifindex"]
        or b["tx"]["packets"] - a["tx"]["packets"] != 7
        or any(a[side][key] != b[side][key] for side in ("tx", "rx") for key in ("errors", "dropped"))
    ):
        raise RuntimeError("unexpected interface or traffic counters")
    report.update(interface=args.interface, tx_queries=7)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)
    print(json.dumps(report, indent=2))
    validate_readback(report, args.interface)


if __name__ == "__main__":
    main()
