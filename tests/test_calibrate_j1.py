"""Exercise the single-joint calibration CLI with the V3 encoder and no CAN transport."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

can = pytest.importorskip("can")
pytest.importorskip("piper_sdk")

from lerobot.robots.piper import control_bus
from lerobot.robots.piper.stream import Cycle

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import calibrate_j1 as cal


@pytest.fixture(autouse=True)
def no_hardware(monkeypatch):
    monkeypatch.setattr(can, "Bus", Mock(side_effect=AssertionError("unexpected CAN")))
    monkeypatch.setattr(
        cal.ControlBus, "__enter__", Mock(side_effect=AssertionError("unexpected link"))
    )


class Rig:
    """Advance a simulated clock and feed the real status, guard and settling checks."""

    def __init__(self, monkeypatch):
        self.ns = 1_000_000_000
        self.q = np.array([-3.0, 15.0, -21.0, 5.0, 12.0, -7.0])
        self.enabled = [True] * 6
        self.frames = []
        self.prompts = []
        self.ack = 1
        self.disable_accepted = True
        self.zero_reading = 0.012
        self.on_prompt = lambda token: True
        monkeypatch.setattr(cal, "time", self)
        monkeypatch.setattr(control_bus, "time", self)
        monkeypatch.setattr(cal.ControlBus, "__enter__", lambda bus: self.attach(bus))
        monkeypatch.setattr(cal.ControlBus, "__exit__", lambda *_: None)
        monkeypatch.setattr(cal.ControlBus, "check_link", lambda self: None)
        monkeypatch.setattr(cal.sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr(cal, "confirm", self.confirm)

    def attach(self, bus):
        self.bus = bus
        bus.decoder._time = lambda frame: self.ns
        bus.thread = SimpleNamespace(is_alive=lambda: True)
        bus.socket = SimpleNamespace(send=self.send)
        self.sleep(0)
        return bus

    def monotonic_ns(self):
        return self.ns

    def sleep(self, seconds):
        self.ns += round(seconds * 1e9)
        self.bus._status_ns = self.ns
        self.bus._status = bytes(8)
        for i, enabled in enumerate(self.enabled):
            data = bytearray(8)
            data[5] = 0x40 if enabled else 0
            self.bus._inspect(
                can.Message(arbitration_id=0x261 + i, is_extended_id=False, data=data)
            )
        self.bus.feedback.append(
            Cycle(self.ns, False, np.deg2rad(self.q), 0.005, dq=np.zeros(6))
        )

    def send(self, frame, timeout):
        key, data = frame.arbitration_id, bytes(frame.data)
        self.frames.append((key, data))
        assert not frame.is_extended_id
        assert 1 <= data[0] <= 6
        index = data[0] - 1
        if key == 0x471:
            if self.disable_accepted:
                self.enabled[index] = False
        else:
            assert key == 0x475 and not self.enabled[index]
            self.q[index] = self.zero_reading
            if self.ack is not None:
                self.bus._inspect(
                    can.Message(
                        arbitration_id=0x476,
                        is_extended_id=False,
                        data=bytes([0x75, self.ack]) + bytes(6),
                    )
                )

    def confirm(self, bus, token):
        self.prompts.append(token)
        return self.on_prompt(token)

    def run(self, monkeypatch, number=None):
        args = [] if number is None else ["--calibrate", "--joint", str(number)]
        monkeypatch.setattr(cal.sys, "argv", ["calibrate_j1.py", *args])
        return cal.main()


@pytest.mark.parametrize("number", range(1, 7))
@pytest.mark.parametrize("enabled", [True, False])
def test_single_joint_from_cli_to_feedback(monkeypatch, capsys, number, enabled):
    rig = Rig(monkeypatch)
    rig.enabled[number - 1] = enabled
    before = rig.q.copy()

    def align(token):
        if token.startswith("ALIGNED"):
            assert not rig.enabled[number - 1]
            rig.q[number - 1] = 4.32
        return True

    rig.on_prompt = align
    assert rig.run(monkeypatch, number) == 0
    prompts = [f"DISABLE J{number}"] if enabled else []
    assert rig.prompts == prompts + [f"ALIGNED J{number}", f"ZERO J{number}"]
    disable = (0x471, bytes([number, 1]) + bytes(6))
    zero = (0x475, bytes([number]) + bytes.fromhex("ae 00 01 f4 00 00 00"))
    assert rig.frames == ([disable, zero] if enabled else [zero])
    assert rig.enabled == [n != number for n in range(1, 7)]
    before[number - 1] = rig.zero_reading
    np.testing.assert_array_equal(rig.q, before)
    assert f"J{number} +4.320° → +0.012°" in capsys.readouterr().out


def test_no_arguments_cannot_send(monkeypatch):
    rig = Rig(monkeypatch)
    assert rig.run(monkeypatch) == 0
    with pytest.raises(RuntimeError, match="只读"):
        rig.bus.send(*cal.Joint(1).disable)
    assert not rig.prompts and not rig.frames


def test_sdk_encoded_wrong_joint_stops_before_disable(monkeypatch):
    rig = Rig(monkeypatch)
    wrong = cal.Joint(1)
    monkeypatch.setattr(cal, "_encode", lambda *_: [wrong.disable, wrong.zero])
    assert rig.run(monkeypatch, 4) == 1
    assert not rig.prompts and not rig.frames


def test_missing_disable_feedback_stops_before_alignment(monkeypatch, capsys):
    rig = Rig(monkeypatch)
    rig.enabled[0] = False
    rig.disable_accepted = False
    assert rig.run(monkeypatch, 6) == 1
    assert rig.prompts == ["DISABLE J6"]
    assert rig.frames == [cal.Joint(6).disable]
    assert "J6 仍报告使能" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args",
    [
        "--calibrate",
        "--joint 2",
        "--calibrate --joint 0",
        "--calibrate --joint 7",
        "--calibrate --joint 255",
        "--calibrate --joint all",
        "--calibrate --joint 1,2",
        "--calibrate --joint 1 2",
        "--calibrate --joint 2 --joint 2",
        "--calibrate --joint 1 --joint 6",
        "--calibrate --jo 2",
    ],
)
def test_bad_selection_stops_before_bus(monkeypatch, args):
    monkeypatch.setattr(cal.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(cal.sys, "argv", ["calibrate_j1.py", *args.split()])
    monkeypatch.setattr(
        cal, "CalibrationBus", Mock(side_effect=AssertionError("bus opened"))
    )
    with pytest.raises(SystemExit) as exc:
        cal.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("value", [0, 7, 255, -1, True, 2.0])
def test_bus_rejects_non_single_joint(value):
    with pytest.raises(ValueError):
        cal.CalibrationBus("offline", value)


def test_no_piped_confirmation(monkeypatch):
    monkeypatch.setattr(cal.sys.stdin, "isatty", lambda: False)
    monkeypatch.setattr(
        cal.sys, "argv", ["calibrate_j1.py", "--calibrate", "--joint", "4"]
    )
    with pytest.raises(SystemExit) as exc:
        cal.main()
    assert exc.value.code == 2


@pytest.mark.parametrize("cancel", ["DISABLE J5", "ALIGNED J5", "ZERO J5"])
def test_cancel_does_not_write(monkeypatch, cancel):
    rig = Rig(monkeypatch)
    rig.on_prompt = lambda token: token != cancel
    assert rig.run(monkeypatch, 5) == 0
    assert rig.prompts[-1] == cancel
    assert len(rig.frames) == (0 if cancel == "DISABLE J5" else 1)
    assert not rig.bus.zero_ns


@pytest.mark.parametrize("step", range(3))
def test_confirmation_for_different_joint_cancels(monkeypatch, step):
    confirm = cal.confirm
    rig = Rig(monkeypatch)
    monkeypatch.setattr(cal, "confirm", confirm)
    replies = ["DISABLE J3", "ALIGNED J3", "ZERO J3"]
    replies[step] = replies[step].replace("J3", "J1")
    terminal = Mock()
    terminal.readline.side_effect = replies
    monkeypatch.setattr(cal.sys, "stdin", terminal)
    monkeypatch.setattr(cal.termios, "tcflush", Mock())
    monkeypatch.setattr(cal.select, "select", lambda *_: ([terminal], [], []))
    assert rig.run(monkeypatch, 3) == 0
    assert terminal.readline.call_count == step + 1
    assert rig.frames == ([] if step == 0 else [cal.Joint(3).disable])


def test_already_zero_skips_write(monkeypatch):
    rig = Rig(monkeypatch)
    rig.q[5] = -0.09
    rig.enabled[5] = False
    assert rig.run(monkeypatch, 6) == 0
    assert rig.prompts == ["ALIGNED J6"] and not rig.frames


@pytest.mark.parametrize("other", [0, 1, 3, 4, 5])
@pytest.mark.parametrize("change", ["angle", "enable"])
def test_other_axis_change_aborts_before_zero(monkeypatch, other, change):
    rig = Rig(monkeypatch)

    def disturb(token):
        if token == "ALIGNED J3":
            if change == "angle":
                rig.q[other] += 1
                rig.sleep(0.005)
                rig.q[other] -= 1
            else:
                rig.enabled[other] = False
        return True

    rig.on_prompt = disturb
    assert rig.run(monkeypatch, 3) == 1
    assert [key for key, _ in rig.frames] == [0x471]


def test_last_confirmation_pose_change_aborts(monkeypatch):
    rig = Rig(monkeypatch)

    def move(token):
        if token == "ZERO J2":
            rig.q[1] += 1
        return True

    rig.on_prompt = move
    assert rig.run(monkeypatch, 2) == 1
    assert not rig.bus.zero_ns


@pytest.mark.parametrize("ack, reading", [(None, 0), (0, 0), (1, -0.11)])
def test_ack_and_selected_axis_zero_required_without_retry(
    monkeypatch, capsys, ack, reading
):
    rig = Rig(monkeypatch)
    rig.q[0] = 0  # J1 must not stand in for the chosen axis.
    rig.ack = ack
    rig.zero_reading = reading
    assert rig.run(monkeypatch, 4) == 1
    assert [key for key, _ in rig.frames] == [0x471, 0x475]
    assert "J4 可能已写入零点" in capsys.readouterr().err


def test_bus_rejects_wrong_axis_and_repeated_write(monkeypatch):
    rig = Rig(monkeypatch)
    rig.enabled[3] = False
    bus = rig.attach(cal.CalibrationBus("offline", 4))
    bus.guard(cal.stable(bus))
    for key, data in (cal.Joint(1).disable, cal.Joint(1).zero, (0x475, bytes(8))):
        with pytest.raises(RuntimeError):
            bus.send(key, data)
    bus.send(*bus.joint.zero)
    with pytest.raises(RuntimeError):
        bus.send(*bus.joint.zero)
    assert rig.frames == [bus.joint.zero]
