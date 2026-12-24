"""Log local metrics for every run and send only metrics, configuration and derived plots to W&B."""

import json
from pathlib import Path


def action_label(action_key: str, joint_mode: str) -> str:
    """Preserve legacy output paths and give relative J7 its own experiment directory."""
    if action_key == "action_ee":
        return "E10"
    return "J7-REL" if joint_mode == "relative" else "J7"


class RunLogger:
    def __init__(self, root: Path, mode: str, config: dict, run_id: str | None):
        self.root = root
        self.run = None
        if mode != "disabled":
            import wandb

            policy = config["policy"]
            label = action_label(
                policy["action_key"], policy.get("joint_mode", "absolute")
            )
            name = f"{config['task']}-{policy['ablation']}-{label}-seed{config['seed']}"
            self.run = wandb.init(
                project="songling-flowdp3",
                group=config["task"],
                name=name if root.name == f"seed_{config['seed']}" else root.name,
                tags=[
                    policy["ablation"],
                    label,
                    config.get("pointcloud", {}).get("encoder", "legacy"),
                ],
                dir=str(root.resolve()),
                config=config,
                mode=mode,
                id=run_id if mode == "online" else None,
                resume="must" if run_id and mode == "online" else None,
                save_code=False,
                settings=wandb.Settings(disable_git=True, console="off"),
            )
            if mode == "online":
                print(f"W&B {self.run.url}", flush=True)
                (root / "wandb-url.txt").write_text(self.run.url + "\n")

    def log(
        self,
        step: int,
        metrics: dict,
        plot: Path | None = None,
        jerk_plot: Path | None = None,
    ) -> None:
        row = json.dumps({"step": step, **metrics}, allow_nan=False)
        with (self.root / "metrics.jsonl").open("a") as stream:
            print(row, file=stream)
        print(row, flush=True)
        if self.run:
            import wandb

            data = dict(metrics)
            if plot:
                data["val/predictions"] = wandb.Image(str(plot))
            if jerk_plot:
                data["val/joint_jerk"] = wandb.Image(str(jerk_plot))
            self.run.log(data, step=step)

    def close(self, success: bool) -> None:
        if self.run:
            self.run.finish(exit_code=0 if success else 1)
