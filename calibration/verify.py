"""Offline holdout checks. Optional --points JSON lists matching native depth/base XYZ in metres."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import solve as cal
else:
    import solve as cal


def check_points(bd: np.ndarray, points: dict) -> dict:
    """Reference points must be measured independently in the P02 base frame."""
    depth = np.asarray(points["depth_xyz_m"], dtype=float)
    base = np.asarray(points["base_xyz_m"], dtype=float)
    if (
        depth.ndim != 2
        or depth.shape[1] != 3
        or base.shape != depth.shape
        or not np.isfinite(depth).all()
        or not np.isfinite(base).all()
        or np.any(depth[:, 2] <= 0)
    ):
        raise ValueError("两组检查点都应为有限的 N×3 米制坐标，原生深度 Z 须大于零")
    for xyz in (depth, base):
        if (
            len(np.unique(xyz, axis=0)) < 9
            or np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 3
        ):
            raise ValueError("至少需要 9 个不同的独立点，覆盖多个高度，不能全部共面")
    delta = (depth @ bd[:3, :3].T + bd[:3, 3] - base) * 1000
    norm = np.linalg.norm(delta, axis=1)
    rms = float(np.sqrt(np.mean(norm**2)))
    maximum = float(norm.max())
    return {
        "count": len(norm),
        "error_xyz_mm": delta.tolist(),
        "bias_xyz_mm": delta.mean(axis=0).tolist(),
        "rms_mm": rms,
        "max_mm": maximum,
        "worst_point_1based": int(np.argmax(norm)) + 1,
        "within_5mm_rms_10mm_max": rms <= 5 and maximum <= 10,
    }


def verify(
    meta: dict, records: list[dict], solution: dict, points: dict | None = None
) -> dict:
    if (
        solution["session"] != meta["session"]
        or solution["fit_sha256"] != cal.fit_id(meta, records)
        or solution["status"] not in ("pilot_only", "candidate")
        or solution["units"] != "m"
    ):
        raise ValueError("外参与采集批次、拟合样本或单位不匹配")
    bc, bd, em = (cal.rigid(solution[k]) for k in ("T_B_C", "T_B_D", "T_E_M"))
    if not np.allclose(bd, bc @ cal.rigid(meta["T_C_D"]), rtol=0, atol=1e-8):
        raise ValueError("T_B_D 与相机流间变换不一致")
    pilot = solution["status"] == "pilot_only"
    holdout = cal.observations(meta, records, "holdout")
    minimum = 1 if pilot else 5
    if len(holdout) < minimum:
        raise ValueError(f"需要至少 {minimum} 组独立留出位姿，当前 {len(holdout)} 组")
    previous = [cal.rigid(r["T_B_E"]) for r in records if r["split"] == "fit"]
    for name, pose, _, _ in holdout:
        if cal.is_duplicate(pose, previous):
            raise ValueError(f"留出位姿 {name} 与其他样本重复，无法独立验证")
        previous.append(pose)
    rows = cal.residuals(holdout, bc, em)
    # Diagnostic flags for the entire chain, not proof that the gripper slipped.
    all_rows = solution["fit"] + rows
    review = [
        r["id"] for r in all_rows if r["mount_error_mm"] > 5 or r["mount_error_deg"] > 1
    ]
    return {
        "session": meta["session"],
        "fit_sha256": solution["fit_sha256"],
        "status": "pilot_only" if pilot else "candidate_review_required",
        "holdout": rows,
        "holdout_summary": cal.summary(rows),
        "mount_review_ids_over_5mm_or_1deg": review,
        "independent_points": check_points(bd, points) if points is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="检查独立留出集。数值只用于复核，不会发布标定版本或控制设备。",
        epilog='--points 文件格式为 {"depth_xyz_m": [[x,y,z], ...], "base_xyz_m": [[x,y,z], ...]}。'
        "按相同顺序填写原生深度系坐标与独立实测的 P02 基座系坐标，单位 m。",
    )
    parser.add_argument("session", type=Path)
    parser.add_argument(
        "--pilot", action="store_true", help="检查试采批次，至少 1 组留出"
    )
    parser.add_argument("--points", type=Path, help="至少 9 对独立三维检查点 JSON")
    parser.add_argument("--out", type=Path, help="可选，另存完整报告到新文件")
    args = parser.parse_args()
    try:
        meta, records = cal.load_session(args.session)
        path = args.session / ("pilot.json" if args.pilot else "candidate.json")
        solution = json.loads(path.read_text())
        if args.pilot != (solution["status"] == "pilot_only"):
            raise ValueError("试采与正式候选类型不符")
        points = json.loads(args.points.read_text()) if args.points else None
        report = verify(meta, records, solution, points)
        if args.out:
            cal.save_json(args.out, report)
        print("留出位姿", len(report["holdout"]), "组")
        print(json.dumps(report["holdout_summary"], indent=2))
        ids = report["mount_review_ids_over_5mm_or_1deg"]
        if ids:
            print(
                "装夹一致性偏差超过 5 mm 或 1°，请排查滑移、位姿和时序", ", ".join(ids)
            )
        if points is None:
            print("尚未提供独立三维检查点，实测定位精度待验证。")
        else:
            print(json.dumps(report["independent_points"], indent=2))
        print(
            "试采，仅检查流程。"
            if args.pilot
            else "候选外参，仍需复核装夹、工作区与实际 TCP。"
        )
    except (ValueError, KeyError, OSError, np.linalg.LinAlgError, cv2.error) as exc:
        parser.exit(1, f"验证失败：{exc}\n")


if __name__ == "__main__":
    main()
