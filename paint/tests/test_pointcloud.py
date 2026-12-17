"""Synthetic projection/geometry checks and optional read-only verification of a whole episode."""

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from paint.frames import Frame, Recording, dataset_frame


@pytest.fixture
def frame():
    # 32 x 16 independent depth pixels. A one-pixel RGB baseline and a nonidentity T_B_D
    # make it possible to detect accidental same-pixel indexing and reversed extrinsics.
    intr = {"width": 32, "height": 16, "fx": 100, "fy": 100, "cx": 16, "cy": 8, "coeffs": [0] * 5}
    tc = np.eye(4)
    tc[0, 3] = 0.01
    tb = np.eye(4)
    tb[:3, 3] = [0.25, 0, -0.8]
    profile = {
        "schema": "piper-workspace-v3",
        "status": "diagnostic",
        "arm": "P02",
        "units": "m",
        "tcp": {"method": "diagnostic_E_only"},
        "T_B_D": tb.tolist(),
        "camera": {"depth": intr, "color": intr, "depth_scale_m": 0.001, "T_C_D": tc.tolist()},
        "crop": {"lower": [0, -0.2, 0], "upper": [0.5, 0.2, 0.4]},
    }
    profile["calibration_id"] = hashlib.sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
    meta = {"frame_index": 42, "episode_id": "sample", "calibration_id": profile["calibration_id"]}
    v, u = np.indices((16, 32))
    depth = np.full((16, 32), 1000, np.uint16)
    rgb = np.stack([u, v, u + v], axis=-1).astype(np.uint8)
    xyz = (
        np.stack([0.25 + (u - 16) / 100, (v - 8) / 100, np.full_like(u, 0.2, dtype=float)], axis=-1)
        .reshape(-1, 3)
        .astype(np.float32)
    )
    state = np.zeros(23, np.float32)
    state[12:15] = [0.2, 0.0, 0.35]
    delta = xyz - state[12:15]
    return Frame(
        meta, profile, rgb, depth, state, xyz, np.column_stack((delta, np.linalg.norm(delta, axis=1)))
    )


def test_projection_and_color(frame):
    assert frame.reference == "E"
    assert max(frame.validate().values()) < 1e-6
    xyz, rgb, valid = frame.raw()
    np.testing.assert_allclose(xyz, frame.xyz, atol=1e-7)
    assert valid.sum() == 31 * 16
    np.testing.assert_array_equal(rgb[0], frame.rgb[0, 1])
    assert not valid[31]


@pytest.mark.parametrize(
    "fault", ["sign", "distance", "origin", "pixel", "precision", "nan", "profile", "order"]
)
def test_reject_inconsistent_frame(frame, fault):
    if fault == "sign":
        frame.distance[:, :3] *= -1
    elif fault == "distance":
        frame.distance[0, 3] += 0.005
    elif fault == "origin":
        frame.state[12] += 0.004
    elif fault == "pixel":
        frame.depth[1, 1] = 0
    elif fault == "precision":
        frame.depth = frame.depth.astype(np.uint8)
    elif fault == "nan":
        frame.xyz[0, 0] = np.nan
    elif fault == "profile":
        frame.profile["units"] = "cm"
    else:
        frame.distance = frame.distance[::-1]
    with pytest.raises(ValueError):
        frame.validate()


def test_cache_and_selection(frame, tmp_path):
    pytest.importorskip("matplotlib")
    from paint.pointcloud import camera, vector_indices

    frame.save(tmp_path / "frame.npz")
    restored = Frame.load(tmp_path / "frame.npz")
    assert restored.validate() == frame.validate()
    assert restored.meta == frame.meta
    assert replace(restored, profile=dict(frame.profile, status="reviewed", tcp={})).reference == "G"
    demo = dict(frame.profile, status="demonstration", tcp={"method": "nominal"})
    assert replace(restored, profile=demo).reference == "G"
    ids = vector_indices(frame.distance[:, 3], 32)
    assert len(np.unique(ids)) == 32
    assert np.all(np.diff(frame.distance[ids, 3]) >= 0)
    with pytest.raises(ValueError):
        vector_indices(frame.distance[:, 3], 513)
    view = camera(frame)
    view["limits"][0] = [-1, 0]
    (tmp_path / "camera.json").write_text(json.dumps(view))
    with pytest.raises(ValueError):
        camera(frame, tmp_path / "camera.json")


def test_raw_and_lerobot_agree_without_action(frame, tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw = tmp_path / "raw"
    raw.mkdir()
    meta = dict(schema="piper-raw-v3", slots=1, **frame.meta)
    (raw / "metadata.json").write_text(json.dumps(meta))
    (raw / "calibration.json").write_text(json.dumps(frame.profile))
    row = dict(
        **frame.meta,
        action_valid=False,
        observation_valid=True,
        feedback_valid=True,
        pointcloud_valid=True,
        state=frame.state.tolist(),
    )
    pq.write_table(pa.Table.from_pylist([row]), raw / "frames.parquet")
    for key, value in [("point_cloud", frame.xyz), ("vector_distance", frame.distance)]:
        (raw / key).mkdir()
        np.save(raw / key / "000042.npy", value)
    for key in ("rgb", "depth"):
        (raw / key).mkdir()
        Image.fromarray(getattr(frame, key)).save(raw / key / "000042.png")
    rec = Recording(raw)
    actual = rec.frame(42)
    assert actual.validate() == frame.validate()
    with pytest.raises(ValueError):
        rec.frame(0)
    rec.rows[42]["observation_valid"] = False
    with pytest.raises(ValueError):
        rec.frame(42)
    (tmp_path / "meta").mkdir()
    (tmp_path / "data").mkdir()
    manifest = {"schema": "piper-v0.3", "recordings": [meta], "calibration": frame.profile}
    (tmp_path / "meta/piper.json").write_text(json.dumps(manifest))
    data = {
        "episode_index": 2,
        "frame_index": 0,
        "aux.original_frame_index": 42,
        "aux.recording_index": 0,
        "aux.time_depth_ns": 9000,
        "observation.images.front": {"bytes": (raw / "rgb/000042.png").read_bytes()},
        "observation.images.front_depth_z16": {"bytes": (raw / "depth/000042.png").read_bytes()},
        "observation.state": frame.state.tolist(),
        "observation.point_cloud": frame.xyz.tolist(),
        "observation.pointcloud_distance": frame.distance.tolist(),
    }
    pq.write_table(pa.Table.from_pylist([data]), tmp_path / "data/example.parquet")
    exported = dataset_frame(tmp_path, 2, 0)
    assert exported.meta["frame_index"] == 42
    assert exported.validate() == actual.validate()
    np.testing.assert_array_equal(actual.rgb, exported.rgb)


def test_render_outputs(frame, tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly")
    from paint.pointcloud import MODES, render

    out = tmp_path / "out"
    result = render(frame, out, vectors=16, dpi=60, export_ply=True)
    assert len(result["vector_indices"]) == 16
    for key in (*MODES, "comparison"):
        with Image.open(out / (key + ".png")) as image:
            assert image.width >= 300
            assert np.std(np.asarray(image)[:, :, :3]) > 10
        assert (out / (key + ".pdf")).read_bytes().startswith(b"%PDF")
    for key in ("raw", "fps"):
        header, data = (out / (key + ".ply")).read_bytes().split(b"end_header\n")
        assert b"element vertex 512" in header and len(data) == 512 * 15
    html = (out / "viewer.html").read_text()
    assert "Plotly.newPlot" in html and "<script src=" not in html
    assert json.loads((out / "manifest.json").read_text()) == result
    with pytest.raises(FileExistsError):
        render(frame, out)


@pytest.mark.skipif(not os.environ.get("PIPER_RECORDING"), reason="set PIPER_RECORDING for a real archive")
def test_recorded_geometry():
    rec = Recording(Path(os.environ["PIPER_RECORDING"]))
    valid = [i for i, row in rec.rows.items() if row["observation_valid"]]
    assert valid
    errors = [rec.frame(i).validate() for i in valid]
    print(len(valid), "frames", {k: max(row[k] for row in errors) for k in errors[0]})
