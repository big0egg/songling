"""Offline only: replay CAN, validate a calibration session, or export raw PiPER episodes."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from lerobot.common.piper import CLOUD, DISTANCE, STATE
from lerobot.datasets.piper import DATASETS_ROOT, DEFAULT_TASKS, RUNS_ROOT, load_task
from lerobot.datasets.piper.quality import can_report, stats, summarize
from lerobot.datasets.piper.real_recorder import check_geometry
from lerobot.datasets.piper.replay import export, observation, review, task_episodes
from lerobot.datasets.piper.synchronizer import HoldRule, sample_feedback
from lerobot.processor.piper_geometry.calibration import Workspace
from lerobot.robots.piper.stream import read_log


def pilot(session: Path, ws: Workspace) -> dict:
    """Static captures only. No inferred dynamics, action labels or training data."""
    if json.loads((session / "session.json").read_text())["session"] != ws.profile["session"]:
        raise ValueError("mismatched session")
    metrics = []
    for path in sorted(session.glob("[0-9][0-9][0-9][0-9]/sample.json")):
        sample = json.loads(path.read_text())
        _, events = read_log(path.parent / "silent.log.gz")
        row = sample_feedback(
            [e for e in events if not e.target], sample["color_ns"], sample["depth_ns"], ws.tool
        )
        with Image.open(path.parent / "depth.png") as f:
            z16 = np.array(f)
        state = np.array(row["state"], dtype=np.float32)
        xyz, vectors = ws.geometry(z16, state[12:15], row)
        check_geometry(xyz, vectors, state, ws.geometry.num_points)
        metrics.append(row)
    if not metrics:
        raise ValueError("no samples")
    return {
        "scope": "static pilot",
        "tcp": ws.profile["tcp"],
        "samples": len(metrics),
        **{
            k: stats([r[k] for r in metrics])
            for k in ("sync_error_ms", "geometry_ms", "crop_points", "voxel_points")
        },
    }


def plot(frame: dict, out: Path) -> None:
    from PIL import ImageDraw

    canvas = Image.new("RGB", (1200, 420), "#111d29")
    draw = ImageDraw.Draw(canvas)
    points, tcp = frame[CLOUD], frame[STATE][12:15]
    for i, (a, b, name) in enumerate(((0, 1, "XY"), (0, 2, "XZ"), (1, 2, "YZ"))):
        pts = np.vstack((points, tcp))[:, [a, b]]
        size = max(float(np.ptp(pts, axis=0).max()), 1e-3)
        centre = (pts.min(axis=0) + pts.max(axis=0)) / 2
        uv = (pts - centre) * [350 / size, -350 / size] + [200 + 400 * i, 215]
        draw.text((16 + 400 * i, 10), f"P02 {name}   |   100 mm = {35 / size:.0f} px", fill="white")
        x, y = uv[-1]
        for u, v in uv[:-1:32]:
            draw.line((x, y, u, v), fill="#335468")
        for (u, v), d in zip(uv[:-1], frame[DISTANCE][:, 3], strict=True):
            draw.ellipse((u - 2, v - 2, u + 2, v + 2), fill=(90, 230, int(min(255, 50 + 350 * d))))
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#ff8551")
    with out.open("xb") as stream:
        canvas.save(stream, format="PNG")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--log", type=Path)
    mode.add_argument("--session", type=Path)
    mode.add_argument("--episodes", nargs="+", type=Path)
    mode.add_argument("--task_id", type=int, help="read completed recordings for one project task")
    p.add_argument("--config", type=Path, default=DEFAULT_TASKS)
    p.add_argument("--root", type=Path, default=RUNS_ROOT, help="parent directory of task folders")
    p.add_argument("--workspace", type=Path)
    p.add_argument(
        "--export", nargs="?", const=True, type=Path, help="write a new dataset, default data/datasets/task_*"
    )
    p.add_argument("--hold-rule", type=Path, help="JSON with independently validated limits and evidence")
    p.add_argument("--plot", type=Path, help="PNG of a raw observation in three projections")
    p.add_argument("--frame", type=int, default=0)
    args = p.parse_args()
    if args.task_id is not None:
        try:
            task, _ = load_task(args.task_id, args.config)
            args.episodes = task_episodes(args.root, task, successful_only=bool(args.export))
        except (ValueError, OSError) as exc:
            p.error(str(exc))
        if args.export is True:
            args.export = DATASETS_ROOT / task.directory
    elif args.export is True:
        p.error("supply --task_id or an explicit destination after --export")
    if (args.export or args.hold_rule or args.plot) and not args.episodes:
        p.error("export, repair and plot require raw episodes")
    if args.log:
        decoder, events = read_log(args.log)
        result = can_report(events, decoder.first_ns, decoder.last_ns)
    elif args.session:
        if not args.workspace:
            p.error("--session needs --workspace")
        result = pilot(args.session, Workspace(json.loads(args.workspace.read_text())))
    else:
        rule = HoldRule(**json.loads(args.hold_rule.read_text())) if args.hold_rule else None
        if args.export:
            if args.plot:
                p.error("use --plot separately from --export")
            manifest = export(args.episodes, args.export, rule)
            result = {
                "task_id": manifest.get("task_id"),
                "dataset": str(args.export),
                "version": manifest["version"],
                "segments": manifest["segments"],
            }
        else:
            if args.plot and len(args.episodes) != 1:
                p.error("plot one episode at a time")
            result = {}
            for root in args.episodes:
                meta, ws, rows = review(root, rule)
                for r in rows:
                    if r["observation_valid"]:
                        frame = observation(root, ws, r)
                        if args.plot and r["frame_index"] == args.frame:
                            plot(frame, args.plot)
                if args.plot and not (0 <= args.frame < len(rows) and rows[args.frame]["observation_valid"]):
                    p.error("requested frame is missing or rejected")
                result[str(root)] = summarize(rows) | {
                    "task_id": meta.get("task_id"),
                    "task": meta["config"]["task"],
                    "outcome": meta["outcome"],
                    "status": ws.profile["status"],
                }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
