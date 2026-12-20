"""Run the offline PiPER RGB-D -> LeRobot -> FlowDP3 check from the repository root."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from lerobot.cameras.realsense.rgbd_snapshot import mock_snapshot
from lerobot.common.piper import ACTION_EE, ACTION_JOINT, CLOUD, DISTANCE, STATE
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.piper import CLOCKS, DEPTH, RGB, PiperTrainingView
from lerobot.datasets.piper.recorder import REPO_ID, MockTask, record_mock
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.robots.piper import Piper


def verify(root: Path, task: MockTask, frames: int) -> None:
    data = LeRobotDataset(REPO_ID, root=root, video_backend="pyav", depth_output_unit="mm")
    if len(data) != frames or "action" in data.features:
        raise ValueError("unexpected recorder schema or frame count")
    geometry = task.geometry()
    with Piper(task.robot) as robot:
        for i, row in enumerate(data):
            ns = round(i * 1e9 / task.fps)
            expected = robot.sample(ns)
            snapshot = mock_snapshot(ns, task.camera["width"], task.camera["height"])
            for key in CLOCKS:
                np.testing.assert_equal(row[key].item(), ns)
            np.testing.assert_array_equal(row[DEPTH].squeeze().numpy(), snapshot.depth)
            np.testing.assert_array_equal(
                row[RGB].permute(1, 2, 0).numpy(), snapshot.rgb.astype(np.float32) / 255
            )
            np.testing.assert_array_equal(row[STATE].numpy(), expected.state)
            for key in (ACTION_JOINT, ACTION_EE):
                np.testing.assert_array_equal(row[key].numpy(), expected.labels[key])
            xyz, _ = geometry(row[DEPTH].squeeze().numpy().astype(np.uint16), expected.state[12:15])
            np.testing.assert_array_equal(row[CLOUD].numpy(), xyz)
            delta = row[CLOUD].numpy() - expected.state[12:15]
            np.testing.assert_array_equal(row[DISTANCE][:, :3].numpy(), delta)
            np.testing.assert_allclose(row[DISTANCE][:, 3].numpy(), np.linalg.norm(delta, axis=-1), atol=1e-6)
    n = geometry.num_points
    print(f"PASS  {len(data)} synthetic frames | RGB + Z16 | S4 [23] | XYZ [{n},3] + vectors [{n},4]")
    for cfg in task.policies:
        view = PiperTrainingView(root, cfg)
        batch = next(iter(DataLoader(view, batch_size=2, shuffle=False)))
        torch.testing.assert_close(batch["action"][0, 0], data[0][cfg.action_key])
        if frames >= cfg.horizon:
            if batch["action_is_pad"][0].any():
                raise ValueError("unexpected padding within a full action window")
            torch.testing.assert_close(
                batch["action"][0], torch.stack([data[i][cfg.action_key] for i in range(cfg.horizon)])
            )
        pre, post = make_pre_post_processors(cfg, dataset_stats=view.stats)
        model = make_policy(cfg, ds_meta=view.meta).eval()
        with torch.inference_mode():
            inputs = pre(batch)
            model.validate_batch(inputs)
            torch.testing.assert_close(inputs[cfg.cloud_key].cpu(), batch[cfg.cloud_key])
            torch.testing.assert_close(post(inputs["action"]), batch["action"], atol=1e-5, rtol=1e-5)
            encoded = model.encode_observation(inputs)
            if encoded.shape != (2, 128) or not torch.isfinite(encoded).all():
                raise ValueError("unexpected encoder output")
        print(
            f"PASS  {cfg.action_key} [{cfg.action_dim}] | {cfg.ablation} | action {tuple(batch['action'].shape)} | features {tuple(encoded.shape)}"
        )


def run(root: Path, task: MockTask, frames: int) -> None:
    record_mock(root, task, frames)
    verify(root, task, frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/task/pick_place.yaml"))
    parser.add_argument("--frames", type=int, default=16)
    parser.add_argument("--output", type=Path, help="New directory to keep the synthetic dataset")
    args = parser.parse_args()
    task = MockTask.load(args.config)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.output is None:
        with TemporaryDirectory(prefix="piper-v01-") as tmp:
            run(Path(tmp) / "mock", task, args.frames)
    else:
        run(args.output, task, args.frames)
        print(f"Synthetic dataset saved to {args.output}")


if __name__ == "__main__":
    main()
