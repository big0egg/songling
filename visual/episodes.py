"""Read completed PiPER archives. Only frame requests decode images and point clouds."""

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from paint.frames import Frame, Recording, image, read_json, validate_profile

PROJECT = Path(__file__).resolve().parents[1]
RUNS = PROJECT / "data/runs"
INFERENCE = PROJECT / "data/inference"


def details(meta):
    if meta.get("format") == "piper-execution-v1":
        kind = "inference"
        if meta.get("outcome") not in {"success", "failure", "aborted", "fault"}:
            raise ValueError("推理尚未完成归档")
        count = meta["frame_count"]
    elif meta.get("schema") == "piper-raw-v3":
        kind = "recording"
        count = meta["slots"]
    else:
        raise ValueError("需要 piper-raw-v3 录制或 piper-execution-v1 推理归档")
    return {
        "kind": kind,
        "task": meta.get("task_name") or meta.get("task") or "诊断录制",
        "episode": meta["episode_id"],
        "outcome": meta.get("outcome"),
        "count": count,
        "pauses": meta.get("pause_count", 0),
        "reason": meta.get("motion_lock_reason"),
        "missing": meta.get("missing_slots", 0),
    }


def discover(runs, inference):
    """List normal task folders and early single recordings, excluding nested probes."""
    entries = []
    for root, kind in [(runs, "recording"), (inference, "inference")]:
        for pattern in ("task_*/episode_*/metadata.json", "episode_*/metadata.json"):
            for path in Path(root).glob(pattern):
                folder = path.parent
                if not (folder / "frames.parquet").is_file() or (folder / "aborted.json").exists():
                    continue
                try:
                    info = details(read_json(path))
                    if info["kind"] == kind and info["count"] > 0:
                        entries.append((path.stat().st_mtime_ns, folder, info))
                except (OSError, KeyError, TypeError, ValueError):
                    continue
    return [(folder, info) for _, folder, info in sorted(entries, reverse=True)]


def joint_state(state):
    if state is not None and len(state) == 23 and np.isfinite(state).all():
        return [*state[:6], state[21]]
    return None


def dataset_actions(root, episode, start, end):
    """Read just the optional joint label column, keyed by the exported frame index."""
    import pyarrow.dataset as ds

    source = ds.dataset(root / "data", format="parquet")
    if "action_joint" not in source.schema.names:
        return {}
    query = (
        (ds.field("episode_index") == episode)
        & (ds.field("frame_index") >= start)
        & (ds.field("frame_index") < end)
    )
    rows = source.to_table(columns=["frame_index", "action_joint"], filter=query)
    actions = {}
    for row in rows.to_pylist():
        action = row["action_joint"]
        if action is not None and len(action) == 7 and np.isfinite(action).all():
            actions[row["frame_index"]] = action
    return actions


def describe(row, execution):
    item = {"i": row["frame_index"]}
    if execution:
        item["phase"] = row["phase"]
        if not row["image_valid"]:
            item["error"] = row.get("error") or "缺失图像"
        elif row.get("error"):
            item["warning"] = row["error"]
    elif not all(row[k] for k in ("observation_valid", "feedback_valid", "pointcloud_valid")):
        item["error"] = row.get("observation_error") or "无效观测"
    if execution or row["feedback_valid"]:
        item["state"] = joint_state(row["state"])
    if row.get("action_valid"):
        target = row.get("action")
        if not execution and row.get("target_q") is not None and row.get("target_width_m") is not None:
            target = [*row["target_q"], row["target_width_m"]]
        if target is not None and len(target) == 7 and np.isfinite(target).all():
            item["action"] = target
            item["source"] = "sent" if execution else row.get("action_source")
    return item


def geometry(profile):
    # The recorder keeps only the native depth during execution. Use the same CPU reference
    # implementation as recording, without importing LeRobot for ordinary recordings.
    from lerobot.processor.piper_geometry import PointCloudPipeline

    cam = profile["camera"]
    d = cam["depth"]
    return PointCloudPipeline(
        width=d["width"],
        height=d["height"],
        depth_scale=cam["depth_scale_m"],
        intrinsics=[[d["fx"], 0, d["cx"]], [0, d["fy"], d["cy"]], [0, 0, 1]],
        base_from_depth=profile["T_B_D"],
        **profile["crop"],
    )


class Episode:
    def __init__(self, root, *, workspace=None, start=0, stop=None):
        self.root = Path(root)
        self.meta = read_json(self.root / "metadata.json")
        self.info = details(self.meta)
        self.execution = self.info["kind"] == "inference"
        if self.execution:
            local = self.root / "calibration.json"
            path = workspace or (local if local.is_file() else RUNS / "v03/workspace.json")
            self.profile = read_json(path)
            self.rows = pq.ParquetFile(self.root / "frames.parquet").read().to_pylist()
        else:
            self.recording = Recording(self.root)
            self.profile = self.recording.profile
            self.rows = [self.recording.rows[i] for i in range(len(self.recording.rows))]
        validate_profile(self.profile)
        if self.profile["calibration_id"] != self.meta["calibration_id"]:
            raise ValueError("归档与标定 calibration_id 不一致，请检查标定文件")
        if self.execution:
            if not np.isclose(
                self.meta["depth_scale_m"],
                self.profile["camera"]["depth_scale_m"],
                rtol=1e-6,
                atol=0,
            ):
                raise ValueError("推理归档和工作区深度比例不一致")
            self.pipeline = geometry(self.profile)
        size = len(self.rows)
        if self.info["count"] != size or any(r["frame_index"] != i for i, r in enumerate(self.rows)):
            raise ValueError("帧数、编号或顺序与归档不符")
        end = size if stop is None else stop
        if not 0 <= start < end <= size:
            raise ValueError(f"轨迹有 {size} 个采样时刻，请检查起止序号")
        self.frames = []
        previous = None
        for i in range(start, end):
            row = self.rows[i]
            stamp = None if self.execution else row.get("frame_timestamp_ns")
            if stamp is None:
                stamp = row["planned_ns"]
            if previous is None:
                first = stamp
            elif stamp <= previous:
                raise ValueError(f"第 {i} 帧时间戳回退或重复")
            previous = stamp
            self.frames.append(dict(describe(row, self.execution), t=round((stamp - first) / 1e6, 6)))

    def read(self, index):
        """Return RGB, depth, optional validated cloud and the reason if it is unavailable."""
        if not self.execution:
            frame = self.recording.frame(index)
            frame.validate()
            return frame.rgb, frame.depth, frame, None

        name = f"{index:06d}.png"
        rgb, depth = (
            image(self.root / "rgb" / name),
            image(self.root / "depth" / name, depth=True),
        )
        c = self.profile["camera"]["color"]
        if rgb.dtype != np.uint8 or rgb.shape != (c["height"], c["width"], 3):
            raise ValueError("RGB 图像与工作区尺寸不符")
        d = self.profile["camera"]["depth"]
        if depth.dtype != np.uint16 or depth.shape != (d["height"], d["width"]):
            raise ValueError("深度图与工作区尺寸或类型不符")
        state = self.rows[index]["state"]
        if joint_state(state) is None:
            return rgb, depth, None, "缺少有效状态，无法计算参考点"
        state = np.asarray(state, np.float32)
        try:
            xyz, distance = self.pipeline(depth, state[12:15])
        except ValueError as exc:
            return rgb, depth, None, str(exc)
        frame = Frame(
            dict(self.meta, frame_index=index),
            self.profile,
            rgb,
            depth,
            state,
            xyz,
            distance,
        )
        frame.validate()
        return rgb, depth, frame, None
