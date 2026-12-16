"""Offline ChArUco, static feedback, and eye-to-hand tests. No device or display access."""

import gzip
import json
import struct
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from calibration import capture, d435i, passive, solve, verify
from calibration.d435i import HEIGHT, WIDTH
from calibration.preview import depth_palette, render_pair


def rigid(rv, xyz):
    return solve.transform(cv2.Rodrigues(np.array(rv, dtype=float))[0], xyz)


@pytest.fixture
def meta():
    return {
        "schema": solve.SCHEMA,
        "session": "synthetic-01",
        "arm": "P02",
        "interface": "can0",
        "board": json.loads(solve.BOARD_FILE.read_text()),
        "color": {
            "width": 640,
            "height": 480,
            "fx": 605.3,
            "fy": 605.3,
            "cx": 310,
            "cy": 250,
            "model": "distortion.inverse_brown_conrady",
            "coeffs": [0.0] * 5,
        },
        "T_C_D": rigid([0.004, -0.003, 0.002], [-0.014, 0.002, 0.001]).tolist(),
    }


@pytest.fixture
def scene(meta):
    rng = np.random.default_rng(91)
    bc = rigid([2.6, 0.5, -0.1], [0.32, -0.17, 0.81])
    em = rigid([0.31, -0.8, 0.17], [-0.1, 0.023, 0.08])
    obj = solve.make_board(meta["board"]).getChessboardCorners().astype(float)
    k, d = solve.camera_model(meta["color"])
    rows = []
    for i in range(25):
        rv = rng.uniform(-0.42, 0.42, 3)
        cm = rigid(rv, [0, 0, 0])
        cm[:3, 3] = rng.uniform([-0.09, -0.06, 0.55], [0.09, 0.06, 0.72]) - cm[
            :3, :3
        ] @ obj.mean(axis=0)
        uv = cv2.projectPoints(obj, rv, cm[:3, 3], k, d)[0].reshape(-1, 2)
        rows.append(
            {
                "session": meta["session"],
                "id": f"{i + 1:04d}",
                "split": "fit" if i < 20 else "holdout",
                "T_B_E": (bc @ cm @ np.linalg.inv(em)).tolist(),
                "tx_delta": 0,
                "ids": list(range(24)),
                "pixels": uv.tolist(),
            }
        )
    return rows, bc, em


def test_eye_to_hand_and_native_depth(meta, scene):
    rows, bc, em = scene
    solution = solve.solve(meta, rows)
    np.testing.assert_allclose(solution["T_B_C"], bc, atol=1e-6)
    np.testing.assert_allclose(solution["T_E_M"], em, atol=1e-6)
    np.testing.assert_allclose(solution["T_B_D"], bc @ meta["T_C_D"], atol=1e-6)
    assert "T_E_G" not in solution
    report = verify.verify(meta, rows, solution)
    assert len(report["holdout"]) == 5 and report["independent_points"] is None
    assert report["holdout_summary"]["mount_error_mm"]["maximum"] < 1e-3
    # A 12 mm mounting shift can coexist with perfect per-frame reprojection.
    rows[-1]["T_B_E"][0][3] += 0.012
    assert solve.solve(meta, rows) == solution
    moved = verify.verify(meta, rows, solution)
    assert moved["mount_review_ids_over_5mm_or_1deg"] == ["0025"]
    assert moved["holdout"][-1]["mount_error_mm"] == pytest.approx(12, abs=1e-3)
    assert moved["holdout"][-1]["pnp_rms_px"] < 1e-4


def test_pilot_separate_from_formal_dataset(meta, scene):
    rows = scene[0][:5] + scene[0][-1:]
    with pytest.raises(ValueError, match="20"):
        solve.solve(meta, rows)
    pilot = solve.solve(meta, rows, pilot=True)
    assert verify.verify(meta, rows, pilot)["status"] == "pilot_only"
    assert "试算未完成" in capture.quick_check(meta, rows[:4])
    assert "仅拟合组" in capture.quick_check(meta, rows)
    rows[-1]["T_B_E"] = rows[0]["T_B_E"]
    with pytest.raises(ValueError, match="重复"):
        verify.verify(meta, rows, pilot)
    rows[0]["T_B_E"][0][3] += 0.001
    with pytest.raises(ValueError, match="不匹配"):
        verify.verify(meta, rows, pilot)


def test_degenerate_motion_and_holdout_count(meta, scene):
    rows = scene[0]
    result = solve.solve(meta, rows)
    with pytest.raises(ValueError, match="留出"):
        verify.verify(meta, rows[:-1], result)
    for i, row in enumerate(rows):
        row["T_B_E"] = rigid([0, 0, i * 0.04], [i * 0.01, 0, 0]).tolist()
    with pytest.raises(ValueError, match="旋转"):
        solve.solve(meta, rows)
    rows[1]["T_B_E"] = rows[0]["T_B_E"]
    with pytest.raises(ValueError, match="重复"):
        solve.solve(meta, rows)


def test_pnp_rejects_invalid_observations(meta, scene):
    board = solve.make_board(meta["board"])
    r = scene[0][0]
    for ids in (r["ids"][:11], [1] * 24, list(range(1, 25))):
        with pytest.raises(ValueError, match="内角点"):
            solve.board_pose(board, meta["color"], ids, r["pixels"])
    r["pixels"][0][0] += 25
    with pytest.raises(ValueError, match="RMS"):
        solve.board_pose(board, meta["color"], r["ids"], r["pixels"])
    meta["color"]["coeffs"][0] = 0.5
    with pytest.raises(ValueError, match="畸变"):
        solve.camera_model(meta["color"])
    with pytest.raises(ValueError, match="刚体"):
        solve.rigid(np.diag([1, -1, 1, 1]))


def test_independent_depth_points_and_extrinsics(meta):
    cd = np.array(meta["T_C_D"])
    rs = SimpleNamespace(rotation=cd[:3, :3].flatten(order="F"), translation=cd[:3, 3])
    np.testing.assert_allclose(d435i.extrinsics(rs), cd)
    bd = rigid([1.5, -0.8, 0.2], [0.4, 0.1, 0.7]) @ cd
    depth = np.random.default_rng(11).uniform(0.1, 0.7, (9, 3))
    base = depth @ bd[:3, :3].T + bd[:3, 3]
    points = {"depth_xyz_m": depth, "base_xyz_m": base}
    assert verify.check_points(bd, points)["within_5mm_rms_10mm_max"]
    base[2, 0] -= 0.012
    result = verify.check_points(bd, points)
    assert not result["within_5mm_rms_10mm_max"]
    assert result["max_mm"] == pytest.approx(12)
    assert result["rms_mm"] == pytest.approx(4)
    depth[:, 2] = 0.5
    with pytest.raises(ValueError, match="9 个"):
        verify.check_points(bd, points)


def test_session_and_cli(tmp_path, meta, scene, monkeypatch):
    solve.save_json(tmp_path / "session.json", meta)
    for row in scene[0]:
        capture.store(
            tmp_path,
            row,
            np.zeros((2, 2, 3), np.uint8),
            np.ones((2, 2), np.uint16),
            "synthetic",
        )
    with pytest.raises(FileNotFoundError):
        solve.load_session(tmp_path)
    end = {
        "session": meta["session"],
        "accepted": 25,
        "tx_delta": 0,
        "complete": True,
        "tx_before": {"packets": 0},
        "tx_after": {"packets": 0},
    }
    solve.save_json(tmp_path / "closed.json", end)
    monkeypatch.setattr(sys, "argv", ["solve.py", str(tmp_path)])
    solve.main()
    out = tmp_path / "check.json"
    monkeypatch.setattr(sys, "argv", ["verify.py", str(tmp_path), "--out", str(out)])
    verify.main()
    assert len(json.loads(out.read_text())["holdout"]) == 5
    with pytest.raises(FileExistsError):
        solve.save_json(out, {})
    (tmp_path / "closed.json").write_text(json.dumps({**end, "tx_delta": 1}))
    with pytest.raises(ValueError, match="只读"):
        solve.load_session(tmp_path)


def log_data(move=False, missing=False):
    lines = []
    for i in range(120):
        if missing and 50 <= i <= 65:
            continue
        x = 155000 if move and i > 70 else 150000
        parts = {
            0x2A2: struct.pack(">ii", x, -20000),
            0x2A3: struct.pack(">ii", 230000, 0),
            0x2A4: struct.pack(">ii", 0, 90000),
        }
        for j, key in enumerate([*range(0x2A1, 0x2A9), *range(0x251, 0x257)]):
            t = 1000 + i * 0.005 + j * 0.0001
            lines.append(f"({t:.6f}) can0 {key:03X}#{parts.get(key, bytes(8)).hex()}\n")
    return "".join(lines)


def test_passive_pose_and_rejections():
    pytest.importorskip("can")
    pytest.importorskip("piper_sdk")
    stamp = 1_000_300_000_000
    pose = passive.stationary_pose(log_data(), "can0", stamp, stamp + 40_000_000)
    expected = rigid([0, 0, np.pi / 2], [0.15, -0.02, 0.23])
    np.testing.assert_allclose(pose["T_B_E"], expected, atol=1e-8)
    for log, reason in [
        (log_data(move=True), "未静止"),
        (log_data(missing=True), "空档"),
        ("", "完整反馈"),
        (log_data().replace("can0", "can1"), "通道"),
    ]:
        with pytest.raises(ValueError, match=reason):
            passive.stationary_pose(log, "can0", stamp, stamp)
    with pytest.raises(ValueError, match="过期"):
        passive.stationary_pose("", "can0", stamp, stamp + 400_000_000)


def test_silent_interface_guards():
    base = {
        "ifindex": 1,
        "stats64": {"tx": {"packets": 0}, "rx": {"errors": 0, "dropped": 0}},
    }
    for path in ("tx", "rx", "ifindex"):
        after = json.loads(json.dumps(base))
        if path == "ifindex":
            after["ifindex"] += 1
        else:
            after["stats64"][path]["packets" if path == "tx" else "dropped"] = 1
        with pytest.raises(RuntimeError):
            passive.check_link(base, after)


def test_read_link_only_inspects_an_already_silent_interface(monkeypatch):
    info = {
        "ctrlmode": ["LISTEN-ONLY"],
        "bittiming": {"bitrate": 1_000_000},
        "state": "ERROR-ACTIVE",
    }
    link = {
        "ifname": "can0",
        "link_type": "can",
        "flags": ["UP"],
        "linkinfo": {"info_data": info},
    }
    command = Mock(return_value=SimpleNamespace(stdout=json.dumps([link])))
    monkeypatch.setattr(passive.subprocess, "run", command)
    assert passive.read_link("can0") == link
    assert command.call_args.args[0] == [
        "ip",
        "-details",
        "-statistics",
        "-json",
        "link",
        "show",
        "dev",
        "can0",
    ]
    with pytest.raises(ValueError, match="接口名"):
        passive.read_link("-x")
    command.assert_called_once()
    for change in (
        {"ctrlmode": []},
        {"state": "STOPPED"},
        {"bittiming": {"bitrate": 500_000}},
    ):
        link["linkinfo"]["info_data"] = {**info, **change}
        command.return_value.stdout = json.dumps([link])
        with pytest.raises(RuntimeError, match="LISTEN-ONLY"):
            passive.read_link("can0")


def test_feedback_cycles_do_not_reuse_incomplete_or_stale_frames():
    def group(start):
        return [
            SimpleNamespace(
                channel="can0",
                is_rx=True,
                is_extended_id=False,
                is_remote_frame=False,
                is_error_frame=False,
                is_fd=False,
                timestamp=start + i * 0.0001,
                arbitration_id=key,
                data=bytes(8),
                dlc=8,
            )
            for i, key in enumerate([*range(0x2A1, 0x2A9), *range(0x251, 0x257)])
        ]

    valid = group(2)
    for fault in ("missing", "duplicate", "late", "short"):
        frames = group(1)
        if fault == "missing":
            frames.pop(2)
        elif fault == "duplicate":
            frames.insert(3, frames[2])
        elif fault == "late":
            frames[-1].timestamp += 0.004
        else:
            frames[2].dlc = 6
        cycles = list(passive.feedback_cycles(frames + valid, "can0"))
        assert len(cycles) == 1 and cycles[0][0x2A1].timestamp == 2
    with pytest.raises(ValueError, match="时间回退"):
        list(passive.feedback_cycles(valid + group(1), "can0"))


def test_fake_capture_and_lossless_files(monkeypatch, tmp_path, meta):
    pytest.importorskip("can")
    pytest.importorskip("piper_sdk")
    board = solve.make_board(meta["board"])
    detector = cv2.aruco.CharucoDetector(board)
    rgb = cv2.cvtColor(
        board.generateImage((640, 480), marginSize=20), cv2.COLOR_GRAY2RGB
    )
    z16 = np.full((480, 640), 50123, dtype=np.uint16)
    pipe = Mock()
    frames = pipe.wait_for_frames.return_value
    for frame, data in [
        (frames.get_color_frame.return_value, rgb),
        (frames.get_depth_frame.return_value, z16),
    ]:
        frame.get_data.return_value = data
        frame.get_timestamp.return_value = 1000300.0
        frame.get_frame_timestamp_domain.return_value = "timestamp_domain.global_time"
        frame.get_frame_number.return_value = 3
    baseline = {
        "ifindex": 7,
        "stats64": {"tx": {"packets": 0}, "rx": {"errors": 0, "dropped": 0}},
    }
    monkeypatch.setattr(
        capture,
        "time",
        SimpleNamespace(
            monotonic=Mock(side_effect=[1.0, 1.5]), time_ns=lambda: 1_000_320_000_000
        ),
    )
    monkeypatch.setattr(capture, "listen", lambda _: log_data())
    row, image, depth, log = capture.snapshot(
        pipe, detector, meta, lambda _: baseline, baseline
    )
    assert len(row["ids"]) == 24
    row.update(id="0001", split="fit", session=meta["session"])
    capture.store(tmp_path, row, image, depth, log)
    folder = tmp_path / "0001"
    np.testing.assert_array_equal(
        cv2.imread(str(folder / "depth.png"), cv2.IMREAD_UNCHANGED), z16
    )
    with gzip.open(folder / "silent.log.gz", "rt") as f:
        assert f.read() == log
    with pytest.raises(FileExistsError):
        capture.store(tmp_path, row, image, depth, log)


def test_preview_offline(meta) -> None:
    """Pytest must never need a display, a RealSense device or its SDK."""
    board = solve.make_board(meta["board"])
    gray = board.generateImage((WIDTH, HEIGHT), marginSize=20)
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    depth = np.full(gray.shape, 800, dtype=np.uint16)
    depth[0, :3] = [0, 200, 1500]
    palette = depth_palette(0.001, 0.2, 1.5)
    pair, _ = render_pair(rgb, depth, palette)
    np.testing.assert_array_equal(pair[:, :WIDTH], rgb)
    assert not pair[0, WIDTH].any()
    pure, corners = render_pair(
        rgb, depth, palette, True, cv2.aruco.CharucoDetector(board)
    )
    assert corners == 24
    np.testing.assert_array_equal(pure[0, WIDTH + 1 : WIDTH + 3], palette[[200, 1500]])
    assert palette[200, 0] > palette[200, 2] and palette[1500, 2] > palette[1500, 0]
    assert not np.array_equal(pair[:, WIDTH:], pure[:, WIDTH:])
