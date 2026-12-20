"""Print best-EMA and final validation errors for comparable, completed runs as CSV."""

import argparse
import csv
import json
import sys
from pathlib import Path

VARIABLE_FIELDS = {
    "policy",
    "parameters",
    "encoder_parameters",
    "pointcloud",
    "wandb_mode",
}


def summarize(root: Path, groups: list[str], seed: int) -> list[dict]:
    rows = []
    reference = None
    for group in groups:
        folder = root / group / f"seed_{seed}"
        run = json.loads((folder / "run.json").read_text())
        policy = run["policy"]
        if policy["ablation"] != group or run["seed"] != seed:
            raise ValueError(f"incorrect group or seed in {folder}")
        # Only the encoder and representation may vary within one comparison.
        settings = {k: v for k, v in run.items() if k not in VARIABLE_FIELDS}
        settings["policy"] = {k: v for k, v in policy.items() if k != "ablation"}
        if reference is not None and settings != reference:
            raise ValueError(
                f"dataset, action, split or training settings differ in {folder}"
            )
        reference = settings
        last = None
        peak = 0
        with (folder / "metrics.jsonl").open() as stream:
            for line in stream:
                if line.strip():
                    last = json.loads(line)
                    peak = max(peak, last.get("system/peak_allocated_mib", 0))
        if not last or last["step"] != run["steps"] or "val/action_mse" not in last:
            raise ValueError(f"incomplete run in {folder}")
        best = json.loads((folder / "best_ema/evaluation.json").read_text())
        rows.append(
            {
                "task": run["task"],
                "action": policy["action_key"],
                "group": group,
                "seed": seed,
                "representation": run["pointcloud"]["representation"],
                "encoder": run["pointcloud"]["encoder"],
                "encoder_version": run["pointcloud"]["encoder_version"],
                "encoder_parameters": run["encoder_parameters"],
                "final_step": last["step"],
                "final_mse": last["val/action_mse"],
                "best_step": best["step"],
                "best_mse": best["val/action_mse"],
                "best_tcp_mm": best["val/tcp_position_error_mm"],
                "best_rotation_deg": best["val/rotation_error_deg"],
                "best_gripper_mm": best["val/gripper_mae_mm"],
                "best_joint_deg": best.get("val/joint_mae_deg", ""),
                "peak_mib": peak or "",
            }
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="For example outputs/ablation/pick_place/J7"
    )
    parser.add_argument(
        "--groups", nargs="+", choices=list("ABCD"), default=list("ABCD")
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = summarize(args.root, args.groups, args.seed)
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
