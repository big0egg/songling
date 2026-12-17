"""Build a versioned PiPER workspace offline. Never reads hardware or overwrites a session."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from lerobot.processor.piper_geometry.calibration import Workspace, digest

from . import solve as cal
from .verify import verify


def pivot(poses: list) -> tuple[np.ndarray, dict]:
    """Solve R_BE p_EG + t_BE = fixed_point, using the controller tool axes for G."""
    mats = np.stack([cal.rigid(p) for p in poses])
    if len(mats) < 5:
        raise ValueError("pivot requires at least five fixed-point poses")
    a = np.vstack([np.column_stack((m[:3, :3], -np.eye(3))) for m in mats])
    x, _, rank, singular = np.linalg.lstsq(a, -mats[:, :3, 3].ravel(), rcond=None)
    if rank != 6 or singular[-1] / singular[0] < 0.01:
        raise ValueError("insufficient pivot rotation coverage")
    errors = np.linalg.norm((a @ x).reshape(-1, 3) + mats[:, :3, 3], axis=1) * 1000
    if np.sqrt(np.mean(errors**2)) > 5 or errors.max() > 10:
        raise ValueError("pivot residual exceeds 5 mm RMS or 10 mm maximum")
    return cal.transform(np.eye(3), x[:3]), {
        "method": "pivot",
        "residual_mm": errors.tolist(),
        "point_m": x[3:].tolist(),
    }


def make_profile(
    session: Path,
    crop: dict,
    tool: dict | None = None,
    *,
    for_recording: bool = False,
) -> dict:
    if for_recording and tool is None:
        raise ValueError("demonstration recording requires a fingertip TCP")
    meta, records = cal.load_session(session)
    solution = json.loads((session / "candidate.json").read_text())
    if solution["status"] != "candidate" or meta["arm"] != "P02":
        raise ValueError("expected P02 candidate session")
    report = verify(meta, records, solution)
    if tool is None:
        eg, tcp = np.eye(4), {"method": "diagnostic_E_only"}
    elif "pivot_T_B_E" in tool:
        eg, tcp = pivot(tool["pivot_T_B_E"])
    else:
        eg = cal.rigid(tool["T_E_G"])
        tcp = {"method": tool.get("method", "measured")}
        if tcp["method"] not in ("nominal", "measured"):
            raise ValueError("expected nominal or measured T_E_G")
        if "source" in tool:
            tcp["source"] = tool["source"]
    profile = {
        "schema": "piper-workspace-v3",
        "arm": "P02",
        "session": meta["session"],
        "fit_sha256": solution["fit_sha256"],
        "status": "demonstration" if for_recording else "diagnostic",
        "units": "m",
        "mapping": "P01_to_P02_identity",
        "camera": {
            k: meta[k]
            for k in ("serial", "depth", "color", "fps", "depth_scale_m", "T_C_D")
        },
        "board": meta["board"],
        "tcp": tcp,
        "T_E_G": eg.tolist(),
        "crop": crop,
        "independent_check": "skipped",
        "holdout": report["holdout_summary"],
        "review_ids": report["mount_review_ids_over_5mm_or_1deg"],
        **{k: solution[k] for k in ("T_B_C", "T_B_D", "T_E_M")},
    }
    profile["calibration_id"] = digest(profile)
    workspace = Workspace(profile)
    if for_recording:
        workspace.require_real()
    return profile


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", type=Path)
    p.add_argument(
        "--crop", type=Path, default=Path("configs/pointcloud/workspace_real.yaml")
    )
    p.add_argument(
        "--tool",
        type=Path,
        help="JSON with nominal or measured T_E_G, or pivot_T_B_E matrices in metres",
    )
    p.add_argument(
        "--for-recording",
        action="store_true",
        help="prepare a demonstration workspace with a fingertip TCP (requires --tool)",
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.for_recording and args.tool is None:
        p.error("--for-recording requires --tool")
    result = make_profile(
        args.session,
        yaml.safe_load(args.crop.read_text()),
        json.loads(args.tool.read_text()) if args.tool else None,
        for_recording=args.for_recording,
    )
    cal.save_json(args.out, result)
    print(
        result["status"],
        result["calibration_id"],
        result["tcp"],
        "review IDs",
        result["review_ids"],
    )


if __name__ == "__main__":
    main()
