"""One full-duplex SocketCAN socket for the isolated P02. No link configuration."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterator
from typing import TYPE_CHECKING

from lerobot.utils.import_utils import _can_available, require_package

from .stream import Cycle, Decoder

if TYPE_CHECKING or _can_available:
    import can


class ControlBus:
    """Receive all traffic except this socket's own TX, including other local writers."""

    def __init__(self, interface: str, offset_ns: int):
        self.interface = interface
        self.decoder = Decoder(offset_ns, interface)
        self.feedback: deque[Cycle] = deque(maxlen=200)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._status = b""
        self._status_ns = 0
        self._arrived_since_ns = 0
        self._control_lost_ns = 0
        self._motors: dict[int, tuple[int, bool]] = {}
        self.failure: Exception | None = None
        self.counters = None
        self.sent = 0
        self._enable_ns = None

    def __enter__(self) -> ControlBus:
        from lerobot.scripts.piper_monitor import _link

        require_package("python-can", "can-dep", "can")
        self.before = _link(self.interface, single_arm=True)
        self.socket = can.Bus(
            interface="socketcan", channel=self.interface, receive_own_messages=False, ignore_config=True
        )
        self.thread = threading.Thread(target=self._read, name="piper-control-rx", daemon=True)
        self.thread.start()
        try:
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                self._check_reader()
                with self._lock:
                    if len(self.feedback) >= 12 and len(self._motors) == 6:
                        break
                time.sleep(0.005)
            self.snapshot()
            self.status()
            return self
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        self._stop.set()
        self.thread.join(timeout=1)
        self.socket.shutdown()
        if self.thread.is_alive():
            raise RuntimeError("P02 receiver did not stop")

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
        if exc_type is None:
            self.check_link()
            if self.failure:
                raise RuntimeError("P02 receiver failed") from self.failure

    def check_link(self) -> None:
        from lerobot.scripts.piper_monitor import _link

        link = _link(self.interface, single_arm=True)
        before, after = self.before["stats64"], link["stats64"]
        tx = after["tx"]["packets"] - before["tx"]["packets"]
        self.counters = {
            "tx_delta": tx,
            "submitted": self.sent,
            "rx_delta": after["rx"]["packets"] - before["rx"]["packets"],
        }
        if (
            link["ifindex"] != self.before["ifindex"]
            or tx != self.sent
            or any(after[d][k] != before[d][k] for d in ("rx", "tx") for k in ("errors", "dropped"))
        ):
            raise RuntimeError("unexpected CAN traffic, interface change or packet loss")

    def _inspect(self, frame: can.Message) -> None:
        key, data = frame.arbitration_id, bytes(frame.data)
        if (
            not frame.is_rx
            or 0x150 <= key <= 0x17F
            or key in (0x470, 0x471, 0x474, 0x475, 0x477, 0x479, 0x47A, 0x47D)
        ):
            raise RuntimeError(f"external control traffic on isolated P02 bus: {key:#x}")
        if key == 0x476:
            # The controller replies to EnableArm (0x471) with instruction index 0x71.
            # This never substitutes for six fresh 0x261..0x266 enable bits.
            if (
                self._enable_ns is None
                or data != bytes.fromhex("7100000000000000")
                or not -1_000_000 <= self.decoder._time(frame) - self._enable_ns < 200_000_000
            ):
                raise RuntimeError(f"unexpected P02 settings response: {data.hex()}")
            self._enable_ns = None
            return
        if key != 0x2A1 and not 0x261 <= key <= 0x266:
            return
        if len(data) != 8:
            raise RuntimeError(f"bad P02 status length for {key:#x}")
        ns = self.decoder._time(frame)
        with self._lock:
            if key == 0x2A1:
                if data[0] not in (0, 1) or data[1] or data[3] or any(data[6:]):
                    raise RuntimeError(f"P02 controller fault or unexpected mode: {data.hex()}")
                # The camera loop can miss several status transitions between two observations.
                if data[0] != 1 or data[2] != 1 or data[4] not in (0, 1):
                    self._control_lost_ns = ns
                if data[4] != 0:
                    self._arrived_since_ns = 0
                elif not self._arrived_since_ns or ns - self._status_ns > 50_000_000:
                    self._arrived_since_ns = ns
                self._status_ns, self._status = ns, data
            else:
                # FOC byte bit 6 is enable. All other bits report a drive fault.
                if data[5] & ~0x40:
                    raise RuntimeError(f"P02 motor fault {key:#x}: {data.hex()}")
                if not data[5] & 0x40:
                    self._control_lost_ns = ns
                self._motors[key] = (ns, bool(data[5] & 0x40))

    def _frames(self) -> Iterator[can.Message]:
        while not self._stop.is_set():
            frame = self.socket.recv(timeout=0.02)
            if frame is not None:
                self._inspect(frame)
                yield frame

    def _read(self) -> None:
        try:
            for cycle in self.decoder.frames(self._frames()):
                if cycle.target:
                    raise RuntimeError("unexpected P01 target")
                with self._lock:
                    self.feedback.append(cycle)
        except Exception as exc:
            self.failure = exc

    def _check_reader(self) -> None:
        if self.failure or not self.thread.is_alive():
            raise RuntimeError("P02 receiver failed") from self.failure

    def snapshot(self) -> list[Cycle]:
        self._check_reader()
        with self._lock:
            samples = list(self.feedback)
        if not samples or not -1_000_000 <= time.monotonic_ns() - samples[-1].ns < 100_000_000:
            raise RuntimeError("stale P02 feedback")
        return samples

    def status(self, *, since: int = 0) -> tuple[bytes, bool]:
        status, enabled, _, _ = self.review_status(since=since)
        return status, enabled

    def review_status(self, *, since: int = 0) -> tuple[bytes, bool, int, int]:
        """Read current status and the start of arrival and last control loss in one snapshot."""
        self._check_reader()
        with self._lock:
            status = self._status
            arrived_since, control_lost = self._arrived_since_ns, self._control_lost_ns
            stamps = [self._status_ns, *(ns for ns, _ in self._motors.values())]
            enabled = all(flag for _, flag in self._motors.values())
        now = time.monotonic_ns()
        if len(stamps) != 7 or min(stamps) <= now - 100_000_000 or max(stamps) > now + 1_000_000:
            raise RuntimeError("stale or incomplete P02 status")
        return status, enabled and min(stamps) > since, arrived_since, control_lost

    def send(self, key: int, data: bytes) -> None:
        self._check_reader()
        if key == 0x471:
            self._enable_ns = time.monotonic_ns()
        self.socket.send(can.Message(arbitration_id=key, is_extended_id=False, data=data), timeout=0.005)
        self.sent += 1
