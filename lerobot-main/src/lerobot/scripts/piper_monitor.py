"""Inspect PiPER V3 candump logs or receive on an already silent interface. Never change link state."""

import argparse
import gzip
import io
import json
import re
import subprocess
from pathlib import Path

from lerobot.robots.piper.passive import analyze_log


def _link(interface: str, *, single_arm: bool = False) -> dict:
    """Normal mode supplies ACK only on the explicitly selected, isolated P02 bus."""
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,14}", interface):
        raise ValueError("invalid interface name")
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
        or info.get("ctrlmode", []) != ([] if single_arm else ["LISTEN-ONLY"])
        or info.get("bittiming", {}).get("bitrate") != 1_000_000
        or info.get("state") != "ERROR-ACTIVE"
    ):
        mode = "normal (isolated P02 only)" if single_arm else "LISTEN-ONLY"
        raise RuntimeError(f"requires an already UP, error-active, 1 Mbit/s {mode} CAN interface")
    return link


def inspect_interface(interface: str, seconds: int) -> dict:
    """Use only the receive utility. No link setup, reconnection, SDK driver, or send API."""
    if not 1 <= seconds <= 120:
        raise ValueError("expected 1 to 120 seconds")
    before = _link(interface)
    try:
        capture = subprocess.run(
            ["timeout", "--signal=INT", "--kill-after=2", str(seconds), "candump", "-L", "-d", interface],
            capture_output=True,
            text=True,
            timeout=seconds + 5,
            check=False,
        )
    finally:
        after = _link(interface)
        if after["ifindex"] != before["ifindex"] or after["stats64"]["tx"] != before["stats64"]["tx"]:
            raise RuntimeError("interface identity or TX counters changed")
    if capture.returncode != 124 or capture.stderr:
        raise RuntimeError(f"unexpected capture exit {capture.returncode}: {capture.stderr}")
    rx = {k: after["stats64"]["rx"][k] - before["stats64"]["rx"][k] for k in ("packets", "errors", "dropped")}
    if rx["packets"] <= 0 or rx["errors"] or rx["dropped"]:
        raise RuntimeError(f"invalid RX counters: {rx}")
    report = analyze_log(io.StringIO(capture.stdout))
    report.update(rx_delta=rx, tx_delta=0)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--log", type=Path, help="offline candump -L file (.log or .log.gz)")
    source.add_argument("--interface", help="already active hardware LISTEN-ONLY interface")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.log is not None:
        opener = gzip.open if args.log.suffix == ".gz" else open
        with opener(args.log, "rt", encoding="ascii") as stream:
            result = analyze_log(stream)
    else:
        result = inspect_interface(args.interface, args.seconds)
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            f.write(report + "\n")


if __name__ == "__main__":
    main()
