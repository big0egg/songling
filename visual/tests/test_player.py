"""Offline tests for the four synchronized panels. No device, browser, or training runtime."""

import base64
import hashlib
import json
import re
from io import BytesIO

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from visual.player import DepthOverlay, generate


def camera(width, height):
    intr = {
        "width": width,
        "height": height,
        "fx": 100,
        "fy": 100,
        "cx": width // 2,
        "cy": height // 2,
        "coeffs": [0] * 5,
    }
    return {"depth": intr, "color": intr.copy(), "depth_scale_m": 0.001, "T_C_D": np.eye(4).tolist()}


def test_depth_alignment_and_occlusion():
    depth = np.array([[1000, 500, 0, 400]], dtype=np.uint16)
    cam = camera(4, 1)
    overlay = DepthOverlay(cam, 0.2, 1)
    np.testing.assert_array_equal(overlay.align_mm(depth), depth)
    # The farther pixel shifts by -1 and the near one by -2. Both land at colour pixel 0.
    cam["T_C_D"][0][3] = -0.01
    layer = DepthOverlay(cam, 0.2, 1)
    np.testing.assert_array_equal(layer.align_mm(np.array([[0, 1000, 500, 0]], np.uint16)), [[500, 0, 0, 0]])


def recording(root, n):
    width, height = 32, n // 32
    profile = {
        "arm": "P02",
        "units": "m",
        "schema": "piper-workspace-v3",
        "status": "diagnostic",
        "tcp": {"method": "diagnostic_E_only"},
        "camera": camera(width, height),
        "T_B_D": np.eye(4).tolist(),
        "crop": {"lower": [-0.5, -0.5, 0], "upper": [0.5, 0.5, 1.1], "num_points": n},
    }
    digest = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    profile["calibration_id"] = digest
    meta = {"schema": "piper-raw-v3", "episode_id": "trial</script>", "calibration_id": digest, "slots": 3}
    (root / "metadata.json").write_text(json.dumps(meta))
    (root / "calibration.json").write_text(json.dumps(profile))
    for name in ("rgb", "depth", "point_cloud", "vector_distance"):
        (root / name).mkdir()
    v, u = np.indices((height, width))
    xyz = np.column_stack(
        [((u - width // 2) / 100).ravel(), ((v - height // 2) / 100).ravel(), np.ones(n)]
    ).astype("f4")
    rows = []
    for i, stamp in enumerate([0, 70, 210]):
        state = np.zeros(23, dtype="f4")
        state[12:15] = [0.01 * i, 0, 0.8]
        valid = i != 1
        rows.append(
            {
                "episode_id": meta["episode_id"],
                "frame_index": i,
                "state": state.tolist(),
                "frame_timestamp_ns": 1_000_000_000 + stamp * 1_000_000,
                "observation_valid": valid,
                "pointcloud_valid": valid,
                "feedback_valid": valid,
                "action_valid": False,
                "observation_error": "" if valid else "missing_frameset",
            }
        )
        if valid:
            dxyz = xyz - state[12:15]
            name = f"{i:06d}"
            np.save(root / "point_cloud" / (name + ".npy"), xyz)
            np.save(
                root / "vector_distance" / (name + ".npy"),
                np.column_stack([dxyz, np.linalg.norm(dxyz, axis=1)]),
            )
            Image.fromarray(np.full((height, width), 1000, np.uint16)).save(root / "depth" / (name + ".png"))
            Image.new("RGB", (width, height), (20 + i * 110, 70, 200)).save(root / "rgb" / (name + ".png"))
    pq.write_table(pa.Table.from_pylist(rows), root / "frames.parquet")
    return xyz, rows, meta, profile


def unpack(output):
    html = output.read_text()
    assert "trial</script>" not in html
    assert html.count("<canvas ") == 4 and "<script src=" not in html
    return json.loads(re.search('id="archive" type="application/json">(.*?)</script>', html, re.DOTALL).group(1))


@pytest.mark.parametrize("n", [512, 2048])
def test_complete_archive_with_gap(tmp_path, n):
    xyz, _, _, _ = recording(tmp_path, n)
    out = tmp_path / "play.html"
    info = generate(tmp_path, out)
    assert (info["n"], info["count"], info["gaps"], info["reference"]) == (n, 3, 1, "E")
    samples = unpack(out)
    assert [s["t"] for s in samples] == [0, 70, 210]
    assert samples[1] == {"i": 1, "t": 70, "error": "missing_frameset"}
    for i in (0, 2):
        sample = samples[i]
        cloud = np.frombuffer(base64.b64decode(sample["points"]), dtype="<f4").reshape(-1, 7)
        np.testing.assert_array_equal(cloud[:, :3], xyz)
        np.testing.assert_allclose(cloud[:, 3:6] + sample["o"], xyz, atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(cloud[:, 3:6], axis=1), cloud[:, 6])
        pair = np.asarray(Image.open(BytesIO(base64.b64decode(sample["pair"]))))
        assert pair.shape == (n // 32, 64, 3)
        assert abs(pair[:, :32, 0].mean() - (20 + 110 * i)) < 8
        assert not np.array_equal(pair[:, 32:], pair[:, :32])
    with pytest.raises(FileExistsError):
        generate(tmp_path, out)


def test_dataset_segment(tmp_path):
    xyz, rows, meta, p = recording(tmp_path, 512)
    (tmp_path / "meta").mkdir()
    (tmp_path / "data").mkdir()
    manifest = {"schema": "piper-v0.3", "segments": [{"length": 1}], "recordings": [meta], "calibration": p}
    (tmp_path / "meta/piper.json").write_text(json.dumps(manifest))
    data = {
        "episode_index": 0,
        "frame_index": 0,
        "aux.time_depth_ns": rows[2]["frame_timestamp_ns"],
        "aux.original_frame_index": 2,
        "aux.recording_index": 0,
        "observation.images.front": {"bytes": (tmp_path / "rgb/000002.png").read_bytes()},
        "observation.images.front_depth_z16": {"bytes": (tmp_path / "depth/000002.png").read_bytes()},
        "observation.state": rows[2]["state"],
        "observation.point_cloud": xyz.tolist(),
        "observation.pointcloud_distance": np.load(tmp_path / "vector_distance/000002.npy").tolist(),
    }
    pq.write_table(pa.Table.from_pylist([data]), tmp_path / "data/rec.parquet")
    out = tmp_path / "episode.html"
    generate(tmp_path, out, dataset=True)
    assert unpack(out)[0]["raw"] == 2
    with pytest.raises(ValueError):
        generate(tmp_path, tmp_path / "wrong.html", dataset=True, episode=1)


def test_bad_archive_not_published(tmp_path):
    _, rows, _, _ = recording(tmp_path, 512)
    out = tmp_path / "invalid.html"
    with pytest.raises(ValueError):
        generate(tmp_path, out, start=1, stop=2)
    rows[2]["frame_timestamp_ns"] = rows[0]["frame_timestamp_ns"]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "frames.parquet")
    with pytest.raises(ValueError, match="时间戳"):
        generate(tmp_path, out)
    assert not out.exists()
