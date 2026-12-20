"""Log local metrics for every run and send only metrics, configuration and derived plots to W&B."""

import json
from pathlib import Path


class RunLogger:
    def __init__(self, root: Path, mode: str, config: dict, run_id: str | None):
        self.root = root
        self.run = None
        if mode != "disabled":
            import wandb

            policy = config["policy"]
            label = "J7" if policy["action_key"] == "action_joint" else "E10"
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

    def log(self, step: int, metrics: dict, plot: Path | None = None) -> None:
        row = json.dumps({"step": step, **metrics}, allow_nan=False)
        with (self.root / "metrics.jsonl").open("a") as stream:
            print(row, file=stream)
        print(row, flush=True)
        if self.run:
            import wandb

            data = dict(metrics)
            if plot:
                data["val/predictions"] = wandb.Image(str(plot))
            self.run.log(data, step=step)

    def close(self, success: bool) -> None:
        if self.run:
            self.run.finish(exit_code=0 if success else 1)
