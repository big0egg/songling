"""Offline checks for the three voxel sizes, the RGB projection and the exported viewer."""

import base64
import json
import re
from copy import deepcopy

import numpy as np
import pytest

from visual.episodes import geometry
from visual.tests.test_player import camera, inference, recording
from visual.voxel import compare, generate, projection


def test_matches_reference_fps_and_order():
    profile = {
        "camera": camera(96, 80),
        "T_B_D": np.eye(4).tolist(),
        "crop": {
            "lower": [-0.25, -0.21, 0.1],
            "upper": [0.25, 0.21, 0.7],
            "num_points": 512,
            "voxel_size": 0.01,
        },
    }
    original = deepcopy(profile)
    depth = np.full((80, 96), 550, np.uint16)
    depth[5:9] = 0
    depth[40:52, 20:40] = 450
    cloud, sizes = compare(depth, profile)
    assert profile == original
    assert list(sizes) == [4, 6, 8]
    for mm, (candidates, fps) in sizes.items():
        crop = dict(profile["crop"], num_points=2048, voxel_size=mm / 1000)
        metrics = {}
        expected, _ = geometry(dict(profile, crop=crop))(depth, np.zeros(3), metrics)
        assert len(cloud) == metrics["crop_points"]
        assert len(candidates) == metrics["voxel_points"]
        np.testing.assert_array_equal(fps, expected)
    with pytest.raises(ValueError, match="没有有效深度点"):
        compare(np.zeros_like(depth), profile)


def test_display_filter_does_not_reduce_workspace_counts():
    xyz = np.array([[0, 0, 1], [0.01, 0, 1], [0, 0, -1], [10, 10, 1]])
    mask = np.zeros((4, 4), bool)
    mask[2, 2] = True
    data = projection(xyz, np.eye(4), camera(4, 4)["color"], mask)
    assert data["total"] == 4
    values = np.frombuffer(base64.b64decode(data["data"]), dtype="<f4").reshape(-1, 3)
    np.testing.assert_array_equal(values, [[2.5, 2.5, 1], [3.5, 2.5, 0]])


@pytest.mark.parametrize("execution", [True, False])
def test_export_with_too_few_candidates_and_missing_frame(tmp_path, execution):
    if execution:
        inference(tmp_path)
    else:
        recording(tmp_path, 512)
    out = tmp_path / "view.html"
    with pytest.raises(ValueError, match="不可用"):
        generate(tmp_path, 1, output=out)
    with pytest.raises(ValueError, match="矩形超出"):
        generate(tmp_path, 2, output=out, regions=[("bad", 0, 0, 33, 1)])
    assert not out.exists()
    generate(tmp_path, 2, regions=[("零件", 1, 1, 3, 3)], blue_only=True, output=out)
    page = out.read_text(encoding="utf-8")
    assert "trial</script>" not in page and "/*SCRIPT*/" not in page
    data = json.loads(
        re.search('id="archive" type="application/json">(.*?)</script>', page).group(1)
    )
    assert data["frame"] == 2 and data["target"] == 2048
    assert data["blue"] and data["regions"] == [
        ["零件", [1, 1, 3, 3]],
        ["全图", [0, 0, 32, 16]],
    ]
    assert data["crop"]["total"] == 512
    assert all(item["fps"] is None for item in data["sizes"])
    with pytest.raises(FileExistsError):
        generate(tmp_path, 2, output=out)
