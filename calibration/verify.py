"""Offline checks on the ChArUco poses held out from hand-eye calibration."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import solve as cal
else:
    import solve as cal


def verify(meta: dict, records: list[dict], solution: dict) -> dict:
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="检查独立留出集。数值只用于复核，不会发布标定版本或控制设备。",
    )
    parser.add_argument("session", type=Path)
    parser.add_argument(
        "--pilot", action="store_true", help="检查试采批次，至少 1 组留出"
    )
    parser.add_argument("--out", type=Path, help="可选，另存完整报告到新文件")
    args = parser.parse_args()
    try:
        meta, records = cal.load_session(args.session)
        path = args.session / ("pilot.json" if args.pilot else "candidate.json")
        solution = json.loads(path.read_text())
        if args.pilot != (solution["status"] == "pilot_only"):
            raise ValueError("试采与正式候选类型不符")
        report = verify(meta, records, solution)
        if args.out:
            cal.save_json(args.out, report)
        print("留出位姿", len(report["holdout"]), "组")
        print(json.dumps(report["holdout_summary"], indent=2))
        ids = report["mount_review_ids_over_5mm_or_1deg"]
        if ids:
            print(
                "装夹一致性偏差超过 5 mm 或 1°，请排查滑移、位姿和时序", ", ".join(ids)
            )
    except (ValueError, KeyError, OSError, np.linalg.LinAlgError, cv2.error) as exc:
        parser.exit(1, f"验证失败：{exc}\n")


if __name__ == "__main__":
    main()
