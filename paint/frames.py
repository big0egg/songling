"""Read archived PiPER observations with no device, training or simulation runtime."""

import hashlib
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

TOL = 1e-5


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_profile(profile):
    payload = {k: v for k, v in profile.items() if k != "calibration_id"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if profile["schema"] != "piper-workspace-v3" or profile["calibration_id"] != digest:
        raise ValueError("标定版本或 calibration_id 不匹配")
    if profile["arm"] != "P02" or profile["units"] != "m":
        raise ValueError("需要 P02 基座系、米制标定")
    camera = profile["camera"]
    for stream in ("depth", "color"):
        intr = camera[stream]
        if np.any(intr["coeffs"]) or min(intr["fx"], intr["fy"]) <= 0:
            raise ValueError("只支持已校正、畸变系数为零的相机内参")
    for matrix in (profile["T_B_D"], camera["T_C_D"]):
        t = np.asarray(matrix)
        if (
            t.shape != (4, 4)
            or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1)
        ):
            raise ValueError("相机外参必须为刚体变换")
    if camera["depth_scale_m"] <= 0:
        raise ValueError("无效的深度比例")


def image(source, depth=False):
    with Image.open(source) as im:
        array = np.asarray(im)
        # Pillow < 10 reads unsigned 16-bit PNGs as signed 32-bit mode I.
        if depth and im.format == "PNG" and im.mode == "I" and 0 <= array.min() <= array.max() <= 65535:
            array = array.astype(np.uint16)
        return array


def project(points, intr):
    valid = points[:, 2] > 0
    xy = points[:, :2] / np.where(valid, points[:, 2], 1)[:, None]
    u, v = np.rint(xy * [intr["fx"], intr["fy"]] + [intr["cx"], intr["cy"]]).astype(np.int64).T
    valid &= (u >= 0) & (u < intr["width"]) & (v >= 0) & (v < intr["height"])
    return u, v, valid


def unproject(u, v, depth, camera):
    k = camera["depth"]
    z = depth[v, u] * camera["depth_scale_m"]
    return np.column_stack(((u - k["cx"]) * z / k["fx"], (v - k["cy"]) * z / k["fy"], z))


def transform(points, matrix):
    t = np.asarray(matrix)
    return points @ t[:3, :3].T + t[:3, 3]


def colors(points_d, rgb, camera):
    u, v, valid = project(transform(points_d, camera["T_C_D"]), camera["color"])
    values = np.full((len(u), 3), [166, 178, 189], np.uint8)
    values[valid] = rgb[v[valid], u[valid]]
    return values, valid


@dataclass
class Frame:
    meta: dict
    profile: dict
    rgb: np.ndarray
    depth: np.ndarray
    state: np.ndarray
    xyz: np.ndarray
    distance: np.ndarray

    @property
    def origin(self):
        return self.state[12:15]

    @property
    def reference(self):
        if self.profile.get("tcp", {}).get("method") == "diagnostic_E_only":
            return "E"
        return "G" if self.profile["status"] in ("demonstration", "reviewed") else "reference"

    def validate(self):
        validate_profile(self.profile)
        if self.meta["calibration_id"] != self.profile["calibration_id"]:
            raise ValueError("录制和标定版本不一致")
        cam = self.profile["camera"]
        for data, stream, dtype, tail in [
            (self.rgb, "color", np.uint8, (3,)),
            (self.depth, "depth", np.uint16, ()),
        ]:
            k = cam[stream]
            if data.dtype != dtype or data.shape != (k["height"], k["width"], *tail):
                raise ValueError(f"{stream} 图像类型或尺寸与标定不匹配")
        crop = self.profile["crop"]
        # Archives from the first recorder may omit num_points.
        n = crop.get("num_points", 512)
        if not isinstance(n, int) or n not in (512, 2048):
            raise ValueError("不支持的录制点数")
        for arr, shape in ((self.xyz, (n, 3)), (self.distance, (n, 4)), (self.state, (23,))):
            if arr.shape != shape or not np.isfinite(arr).all():
                raise ValueError(f"需要有限数组 {shape}")
        if np.any(self.xyz < np.asarray(crop["lower"]) - TOL) or np.any(
            self.xyz > np.asarray(crop["upper"]) + TOL
        ):
            raise ValueError("采样点超出录制工作区")
        delta, length = self.distance[:, :3], self.distance[:, 3]
        if np.any(length < 0):
            raise ValueError("距离不能为负")
        # Reproject the actual stored samples. Never run another FPS pass for the figure.
        points_d = transform(self.xyz, np.linalg.inv(self.profile["T_B_D"]))
        u, v, inside = project(points_d, cam["depth"])
        if not inside.all() or not self.depth[v, u].all() or len(np.unique(v * self.depth.shape[1] + u)) != n:
            raise ValueError(f"{n} 个点没有对应到 {n} 个独立有效深度像素")
        rebuilt = transform(unproject(u, v, self.depth, cam), self.profile["T_B_D"])
        errors = {
            "depth_xyz_m": float(np.max(np.abs(rebuilt - self.xyz))),
            "displacement_m": float(np.max(np.abs(self.xyz - self.origin - delta))),
            "distance_m": float(np.max(np.abs(np.linalg.norm(delta, axis=1) - length))),
        }
        if max(errors.values()) >= TOL:
            raise ValueError(f"点云、深度或矢量与同帧参考点不一致 {errors}")
        return errors

    def raw(self):
        """Return all native nonzero pixels, before workspace cropping and FPS."""
        v, u = np.nonzero(self.depth)
        points_d = unproject(u, v, self.depth, self.profile["camera"])
        rgb, valid = colors(points_d, self.rgb, self.profile["camera"])
        return transform(points_d, self.profile["T_B_D"]), rgb, valid

    def save(self, path):
        np.savez_compressed(
            path,
            meta=json.dumps(self.meta),
            profile=json.dumps(self.profile),
            rgb=self.rgb,
            depth=self.depth,
            state=self.state,
            xyz=self.xyz,
            distance=self.distance,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(
                json.loads(data["meta"].item()),
                json.loads(data["profile"].item()),
                *(data[k] for k in ("rgb", "depth", "state", "xyz", "distance")),
            )


class Recording:
    """A piper-raw-v3 episode. Observation validity is independent of P01 availability."""

    def __init__(self, root):
        import pyarrow.parquet as pq

        self.root = Path(root)
        self.meta = read_json(self.root / "metadata.json")
        self.profile = read_json(self.root / "calibration.json")
        if self.meta["schema"] != "piper-raw-v3" or (self.root / "aborted.json").exists():
            raise ValueError("需要已完成的 piper-raw-v3 录制")
        table = pq.ParquetFile(self.root / "frames.parquet").read()
        self.rows = {r["frame_index"]: r for r in table.to_pylist()}
        if len(self.rows) != table.num_rows or len(self.rows) != self.meta["slots"]:
            raise ValueError("原始采样序号重复或缺失")

    def frame(self, index):
        if index not in self.rows:
            raise ValueError(f"无此原始帧 {index}，共 {len(self.rows)} 个采样时刻")
        row = self.rows[index]
        if row["episode_id"] != self.meta["episode_id"]:
            raise ValueError("录制 ID 不一致")
        if not all(row[k] for k in ("observation_valid", "feedback_valid", "pointcloud_valid")):
            raise ValueError(f"帧 {index} 观测无效 {row.get('observation_error')}")
        meta = {
            k: row.get(k)
            for k in (
                "episode_id",
                "frame_index",
                "frame_timestamp_ns",
                "color_frame",
                "depth_frame",
                "action_source",
                "sync_error_ms",
            )
        }
        meta.update(source=str(self.root.resolve()), calibration_id=self.meta["calibration_id"])
        name = f"{index:06d}"
        return Frame(
            meta,
            self.profile,
            image(self.root / "rgb" / f"{name}.png"),
            image(self.root / "depth" / f"{name}.png", depth=True),
            np.asarray(row["state"], dtype=np.float32),
            np.load(self.root / "point_cloud" / f"{name}.npy", allow_pickle=False),
            np.load(self.root / "vector_distance" / f"{name}.npy", allow_pickle=False),
        )


def dataset_frame(root, episode, index):
    """Read a single exported PiPER v0.3 frame, including embedded RGB/Z16 PNGs."""
    frames = list(dataset_frames(root, episode, index, index + 1))
    if len(frames) != 1:
        raise ValueError(f"需要唯一的数据集帧，得到 {len(frames)} 帧")
    return frames[0]


def dataset_frames(root, episode, start=0, stop=None):
    """Stream one trajectory once, with bounded decoding of embedded image columns."""
    import pyarrow.dataset as ds

    root = Path(root)
    manifest = read_json(root / "meta/piper.json")
    if manifest["schema"] != "piper-v0.3":
        raise ValueError("需要包含标定的 PiPER v0.3 数据集")
    query = (ds.field("episode_index") == episode) & (ds.field("frame_index") >= start)
    if stop is not None:
        query &= ds.field("frame_index") < stop
    source = ds.dataset(root / "data", format="parquet")
    columns = [
        "frame_index",
        "observation.images.front",
        "observation.images.front_depth_z16",
        "observation.state",
        "observation.point_cloud",
        "observation.pointcloud_distance",
        "aux.original_frame_index",
        "aux.recording_index",
        "aux.time_depth_ns",
    ]
    batches = source.to_batches(
        columns=columns, filter=query, batch_size=8, batch_readahead=1, fragment_readahead=1
    )
    for batch in batches:
        for row in batch.to_pylist():
            yield _dataset_observation(root, manifest, episode, row)


def _dataset_observation(root, manifest, episode, row):
    rgb, depth = "observation.images.front", "observation.images.front_depth_z16"
    state, cloud, vec = "observation.state", "observation.point_cloud", "observation.pointcloud_distance"
    # LeRobot can serialize a length-one int64 feature as a scalar.
    recording = manifest["recordings"][np.asarray(row["aux.recording_index"]).item()]
    meta = {
        "source": str(root.resolve()),
        "dataset_episode": episode,
        "dataset_frame": row["frame_index"],
        "frame_index": np.asarray(row["aux.original_frame_index"]).item(),
        "episode_id": recording["episode_id"],
        "frame_timestamp_ns": np.asarray(row["aux.time_depth_ns"]).item(),
        "calibration_id": recording["calibration_id"],
    }
    return Frame(
        meta,
        manifest["calibration"],
        image(BytesIO(row[rgb]["bytes"])),
        image(BytesIO(row[depth]["bytes"]), depth=True),
        *(np.asarray(row[k], dtype=np.float32) for k in (state, cloud, vec)),
    )
