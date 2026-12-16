"""PiPER V3 hardware-free checks. Never start a CAN interface or a camera."""

import io
import json
import struct
from subprocess import CompletedProcess
from unittest.mock import patch

import numpy as np
import pytest
from lerobot.robots.piper.passive import _pose, analyze_log
from lerobot.scripts.piper_monitor import inspect_interface

pytest.importorskip("can")
pytest.importorskip("piper_sdk")


def _line(key: int, data: bytes = bytes(8), time: float = 1) -> str:
    return f"({time:.6f}) can0 {key:03X}#{data.hex()}\n"


def _feedback(width: int = 12500, mode: int = 0) -> list[str]:
    payloads = {
        0x2A2: struct.pack(">ii", 123000, -12000),
        0x2A5: struct.pack(">ii", 90000, -45000),
        0x2A8: struct.pack(">ihBB", width, -185, 0x40, mode),
        0x251: struct.pack(">hHI", -123, 0, 0),
    }
    ids = [*range(0x2A1, 0x2A9), *range(0x251, 0x257)]
    return [
        _line(k, payloads.get(k, bytes(8)), 1 + i * 1e-4) for i, k in enumerate(ids)
    ]


def test_feedback_units_and_missing_target() -> None:
    report = analyze_log(io.StringIO("".join(_feedback())))
    assert report["feedback_groups"] == report["s4_numeric_passes"] == 1
    assert report["standard_target_candidates"] == 0 and not report["first_target"]
    assert report["width_mm"]["min"] == 12.5
    assert report["effort_Nm"]["max"] == -0.185
    assert report["motor_speed_min_rad_s"][0] == -0.123
    np.testing.assert_allclose(
        report["first_feedback"]["q_rad"][:2], [np.pi / 2, -np.pi / 4]
    )
    np.testing.assert_allclose(
        _pose(np.array([123, -12, 0, 0, 0, 90])),
        [0.123, -0.012, 0, 0, 1, 0, -1, 0, 0],
        atol=1e-8,
    )


@pytest.mark.parametrize("width,mode", [(-1001, 0), (17000, 1)])
def test_invalid_measured_width(width: int, mode: int) -> None:
    report = analyze_log(io.StringIO("".join(_feedback(width, mode))))
    assert report["s4_numeric_passes"] == 0 and report["s4_numeric_rejections"]
    if mode == 0:
        assert report["width_mm"]["min"] == -1.001
    else:
        assert not report["width_mm"]


@pytest.mark.parametrize("fault", ["missing", "duplicate", "short", "late"])
def test_no_reuse_between_feedback_cycles(fault: str) -> None:
    frames = _feedback()
    if fault == "missing":
        frames.pop(6)
    elif fault == "duplicate":
        frames.insert(5, frames[5])
    elif fault == "short":
        frames[5] = _line(0x2A6, b"\x00", 1.0005)
    else:
        frames[-1] = _line(0x256, time=1.004)
    second = "".join(_feedback()).replace("(1.", "(2.")
    report = analyze_log(io.StringIO("".join(frames) + second))
    assert report["feedback_incomplete"] == 1
    assert report["feedback_groups"] == 1


@pytest.mark.parametrize(
    "value,mode,zero,valid",
    [
        (10000, 1, 0, True),
        (-140, 1, 0, True),
        (-1000, 1, 0, True),
        (-1001, 1, 0, False),
        (0, 5, 0, False),
        (0, 1, 174, False),
    ],
)
def test_target_is_independent_of_feedback(
    value: int, mode: int, zero: int, valid: bool
) -> None:
    frames = [
        _line(0x155, struct.pack(">ii", -90000, 0)),
        _line(0x156),
        _line(0x157),
        _line(0x159, struct.pack(">ihBB", value, 0, mode, zero)),
    ]
    report = analyze_log(io.StringIO("".join(frames)))
    assert report["feedback_groups"] == 0
    assert report["standard_target_candidates"] == int(valid)
    assert report["target_gripper_rejections"] == int(not valid)
    if valid:
        assert report["first_target"]["width_m"] == pytest.approx(max(value, 0) / 1e6)
        assert report["first_target"]["raw_width_m"] == pytest.approx(value / 1e6)
        assert report["target_width_corrections"] == int(value < 0)
        assert report["first_target"]["q_rad"][0] == pytest.approx(-np.pi / 2)


@pytest.mark.parametrize(
    "extra",
    [
        _line(0x2A2, time=0.2),
        _line(0x2A2).replace("can0", "can1"),
        _line(0x2A2).replace("2A2", "000002A2"),
        _line(0x2A2).rstrip() + " T\n",
    ],
)
def test_reject_ambiguous_input(extra: str) -> None:
    with pytest.raises(ValueError):
        analyze_log(io.StringIO(_line(0x2A1) + extra))


def _link_info(mode: str = "LISTEN-ONLY", tx: int = 0, rx: int = 0) -> CompletedProcess:
    info = {
        "ifname": "can0",
        "ifindex": 1,
        "flags": ["UP"],
        "link_type": "can",
        "linkinfo": {
            "info_data": {
                "ctrlmode": [mode],
                "bittiming": {"bitrate": 1000000},
                "state": "ERROR-ACTIVE",
            }
        },
        "stats64": {
            "tx": {"packets": tx},
            "rx": {"packets": rx, "errors": 0, "dropped": 0},
        },
    }
    return CompletedProcess([], 0, json.dumps([info]), "")


def test_refuse_normal_mode_before_capture() -> None:
    with patch(
        "lerobot.scripts.piper_monitor.subprocess.run",
        return_value=_link_info("NORMAL"),
    ) as run:
        with pytest.raises(RuntimeError, match="LISTEN-ONLY"):
            inspect_interface("can0", 1)
        assert run.call_count == 1
        assert run.call_args.args[0] == [
            "ip",
            "-details",
            "-statistics",
            "-json",
            "link",
            "show",
            "dev",
            "can0",
        ]


@pytest.mark.parametrize("exit_code,tx", [(124, 0), (124, 1), (1, 0)])
def test_receive_only_exit_paths(exit_code: int, tx: int) -> None:
    result = CompletedProcess([], exit_code, "".join(_feedback()), "")
    with patch(
        "lerobot.scripts.piper_monitor.subprocess.run",
        side_effect=[_link_info(), result, _link_info(tx=tx, rx=14)],
    ) as run:
        if exit_code == 124 and tx == 0:
            assert inspect_interface("can0", 1)["tx_delta"] == 0
        else:
            with pytest.raises(RuntimeError):
                inspect_interface("can0", 1)
        assert run.call_count == 3
        assert run.call_args_list[1].args[0][-4:] == ["candump", "-L", "-d", "can0"]
        assert run.call_args_list[0] == run.call_args_list[-1]
