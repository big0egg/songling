"""Run the selected PiPER training views sequentially on one device."""

from argparse import Namespace

import torch
from lerobot.common.piper import ACTION_JOINT
from lerobot.datasets.piper import load_task
from train_flowdp3 import arguments, train


def train_groups(args):
    task, _ = load_task(args.task_id)
    label = "J7" if args.action_key == ACTION_JOINT else "E10"
    root = args.output / task.name / label
    outputs = {group: root / group / f"seed_{args.seed}" for group in args.groups}
    for output in outputs.values():
        if output.exists() and not (args.resume and (output / "latest.pt").is_file()):
            raise FileExistsError(
                f"Refusing to overwrite {output}. Use --resume with a checkpoint or a new --output."
            )
    for group, output in outputs.items():
        options = Namespace(**vars(args))
        options.ablation = group
        options.output = output
        options.resume = args.resume and output.exists()
        if options.device == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        train(options, skip_completed=True)


if __name__ == "__main__":
    train_groups(arguments(sweep=True))
