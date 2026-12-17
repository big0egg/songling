"""Rebuild raw observations from source files and export continuous LeRobot v3 episodes."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from lerobot.common.piper import CLOUD, DISTANCE, STATE, build_actions, checked_pose, vector
from lerobot.datasets import LeRobotDataset
from lerobot.processor.piper_geometry.calibration import Workspace
from lerobot.robots.piper.stream import read_log

from .features import CLOCKS, DEPTH, RGB, piper_features
from .quality import summarize
from .real_recorder import check_geometry, save_json, write_table
from .synchronizer import PERIOD, HoldRule, align_actions, sample_feedback
from .tasks import REAL_REPO_ID, PiperTask

REPO_ID = REAL_REPO_ID
INT_FIELDS = (
    "recording_index",
    "original_frame_index",
    "action_observed",
    "action_held",
    "target_corrected",
    "feedback_corrected",
    "feedback_before_ns",
    "feedback_after_ns",
    "planned_ns",
    "color_frame",
    "depth_frame",
)
FLOAT_FIELDS = (
    "sync_error_ms",
    "action_delay_ms",
    "action_age_ms",
    "target_width_raw_m",
    "feedback_width_raw_m",
)


def segments(rows: list[dict]):
    """Each hole or rejected action ends the current training episode."""
    current = []
    for row in rows:
        if row["trainable"]:
            current.append(row)
        elif current:
            yield current
            current = []
    if current:
        yield current


def task_episodes(base: Path, task: PiperTask, *, successful_only: bool) -> list[Path]:
    """Select completed recordings, never a diagnostic subfolder or a partial write."""
    roots = []
    for path in sorted((base / task.directory).glob("episode_*/metadata.json")):
        meta = json.loads(path.read_text())
        if successful_only and meta["outcome"] != "success":
            continue
        if PiperTask.from_recording(meta) != task:
            raise ValueError(f"recorded task differs from task configuration in {path}")
        roots.append(path.parent)
    if not roots:
        raise ValueError(f"no eligible recordings in {base / task.directory}")
    return roots


def review(root: Path, rule: HoldRule | None = None) -> tuple[dict, Workspace, list[dict]]:
    meta = json.loads((root / "metadata.json").read_text())
    ws = Workspace(json.loads((root / "calibration.json").read_text()))
    if (
        meta["schema"] != "piper-raw-v3"
        or ws.profile["calibration_id"] != meta["calibration_id"]
        or meta["config"]["fps"] != 10
        or (root / "aborted.json").exists()
    ):
        raise ValueError("episode metadata mismatch or incomplete recording")
    rows = pq.read_table(root / "frames.parquet").to_pylist()
    if not rows or len(rows) != meta["slots"]:
        raise ValueError("missing raw records")
    if any(r.get("task_id") != meta.get("task_id") for r in rows):
        raise ValueError("raw frame task_id mismatch")
    decoder, events = read_log(root / "can.log.gz", meta["offset_ns"])
    feedback = [e for e in events if not e.target]
    for i, r in enumerate(rows):
        end = rows[i + 1]["frame_timestamp_ns"] if i + 1 < len(rows) else r["planned_ns"] + PERIOD
        complete = decoder.first_ns <= r["frame_timestamp_ns"] and decoder.last_ns >= end
        if complete != r["interval_complete"] or r["episode_id"] != meta["episode_id"]:
            raise ValueError("CAN coverage or episode ID mismatch")
        if r["observation_valid"]:
            if not decoder.first_ns <= r["frame_timestamp_ns"] <= decoder.last_ns:
                raise ValueError("exposure outside CAN recording")
            # Recompute with the archived high-rate stream, including interpolation and TCP.
            expected = sample_feedback(
                feedback, r["rgb_ns"], r["frame_timestamp_ns"], ws.tool, meta["config"]["max_sync_ms"]
            )
            if any(r[k] != v for k, v in expected.items()):
                raise ValueError("P02 state or synchronization mismatch")
    actions = align_actions(rows, events, meta["config"]["max_action_delay_ms"], rule)
    for row, label in zip(rows, actions, strict=True):
        if (
            row["action_valid"] != label["action_valid"]
            or row["action_timestamp_ns"] != label["action_timestamp_ns"]
            or not np.array_equal(row["action_raw"], label["action_raw"], equal_nan=True)
        ):
            raise ValueError("archived P01 target mismatch")
        row.update(label)
        if meta["outcome"] != "success" or ws.profile["status"] == "diagnostic":
            row["trainable"] = False
    return meta, ws, rows


def observation(root: Path, ws: Workspace, row: dict) -> dict:
    name = f"{row['frame_index']:06d}"
    with Image.open(root / "rgb" / f"{name}.png") as f:
        rgb = np.array(f)
    with Image.open(root / "depth" / f"{name}.png") as f:
        depth = np.array(f)
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8 or depth.dtype != np.uint16:
        raise ValueError("invalid RGB or Z16")
    state = vector(row["state"], 23, STATE)
    checked_pose(state[12:21])
    xyz, vec = (
        np.load(root / k / f"{name}.npy", allow_pickle=False) for k in ("point_cloud", "vector_distance")
    )
    check_geometry(xyz, vec, state, ws.geometry.num_points)
    rebuilt, _ = ws.geometry(depth, state[12:15])
    if not np.allclose(rebuilt, xyz, rtol=0, atol=1e-6):
        raise ValueError("cannot reproduce point cloud from Z16")
    return {RGB: rgb, DEPTH: depth[..., None], STATE: state, CLOUD: xyz, DISTANCE: vec}


def training_frame(root: Path, ws: Workspace, row: dict, index: int, task: str) -> dict:
    if not row["trainable"] or row["action_source"] not in ("held", "observed"):
        raise ValueError("unresolved action")
    data = observation(root, ws, row)
    data.update(build_actions(row["target_q"], row["target_width_m"], ws.target_pose))
    times = (row["rgb_ns"], row["frame_timestamp_ns"], row["feedback_ns"], row["source_timestamp_ns"])
    data.update({k: np.array([v], dtype=np.int64) for k, v in zip(CLOCKS, times, strict=True)})
    aux = row | {
        "recording_index": index,
        "original_frame_index": row["frame_index"],
        "action_observed": int(row["action_valid"]),
        "action_held": int(row["action_source"] == "held"),
    }
    for k in INT_FIELDS:
        data["aux." + k] = np.array([aux[k]], dtype=np.int64)
    for k in FLOAT_FIELDS:
        data["aux." + k] = np.array([aux[k] if aux[k] is not None else -1], dtype=np.float32)
    data["task"] = task
    if "task_id" in row:
        data["task_id"] = np.array([row["task_id"]], dtype=np.int64)
    return data


def export(roots: list[Path], output: Path, rule: HoldRule | None = None, *, synthetic: bool = False) -> dict:
    if output.exists():
        raise FileExistsError(output)
    tasks = {PiperTask.from_recording(json.loads((root / "metadata.json").read_text())) for root in roots}
    if len(tasks) != 1:
        raise ValueError("export one task at a time, with a consistent task_id, name and description")
    task = tasks.pop()
    manifest = {
        "schema": "piper-v0.3",
        "synthetic": synthetic,
        "version": "v2_repaired" if rule else "v1_observed",
        "rule": asdict(rule) if rule else None,
        "recordings": [],
        "segments": [],
    }
    if task is not None:
        manifest.update(task_id=task.task_id, task_name=task.name, task=task.description)
    dataset = None
    seen = set()
    # Publish by rename only after successful finalization. An interrupted build stays separate.
    staging = output.with_name(output.name + ".partial")
    if staging.exists():
        raise FileExistsError(staging)
    try:
        for i, root in enumerate(roots):
            meta, ws, rows = review(root, rule)
            if synthetic:
                if ws.profile["status"] != "synthetic":
                    raise ValueError("expected synthetic profile")
            else:
                ws.require_real()
            link = meta["link"]
            if (
                meta["outcome"] != "success"
                or link["tx_delta"]
                or link["rx_errors"]
                or link["rx_dropped"]
                or meta["episode_id"] in seen
            ):
                raise ValueError("failed, duplicated or unhealthy recording")
            seen.add(meta["episode_id"])
            if i and manifest["calibration"]["calibration_id"] != meta["calibration_id"]:
                raise ValueError("cannot mix calibration versions")
            manifest["calibration"] = ws.profile
            if not any(row["trainable"] for row in rows):
                raise ValueError(f"no training labels in {root}")
            manifest["recordings"].append(meta | {"quality": summarize(rows)})
            for part in segments(rows):
                if dataset is None:
                    features = piper_features(640, 480, ws.geometry.num_points)
                    if task is not None:
                        features["task_id"] = {"dtype": "int64", "shape": (1,), "names": None}
                    for fields, dtype in ((INT_FIELDS, "int64"), (FLOAT_FIELDS, "float32")):
                        for key in fields:
                            features["aux." + key] = {"dtype": dtype, "shape": (1,), "names": None}
                    dataset = LeRobotDataset.create(
                        repo_id=REPO_ID,
                        root=staging,
                        features=features,
                        fps=10,
                        use_videos=False,
                        robot_type="piper_synthetic" if synthetic else "piper",
                        video_backend="pyav",
                    )
                for row in part:
                    dataset.add_frame(training_frame(root, ws, row, i, meta["config"]["task"]))
                dataset.save_episode()
                manifest["segments"].append(
                    {"recording_index": i, "first": part[0]["frame_index"], "length": len(part)}
                )
            if dataset is not None:
                write_table(staging / "meta" / f"alignment_{i:06d}.parquet", rows)
    finally:
        if dataset is not None:
            dataset.finalize()
    if not manifest["segments"]:
        raise ValueError("no continuous training data")
    save_json(staging / "meta/piper.json", manifest)
    if output.exists():
        raise FileExistsError(output)
    staging.rename(output)
    return manifest
