"""Offline episode writer. No teleoperation loop, transport or hardware SDK."""

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

from lerobot.cameras.realsense.rgbd_snapshot import mock_snapshot
from lerobot.datasets import LeRobotDataset
from lerobot.policies import make_policy_config
from lerobot.policies.flowdp3 import FlowDP3Config
from lerobot.processor.piper_geometry import PointCloudPipeline
from lerobot.robots import make_robot_from_config
from lerobot.robots.piper import PiperConfig

from .features import build_frame, piper_features

REPO_ID = "songling/piper_mock"


def read_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"expected a YAML mapping at {path}")
    return data


@dataclass(frozen=True)
class MockTask:
    task: str
    fps: int
    robot: PiperConfig
    camera: dict
    pointcloud: dict
    policies: tuple[FlowDP3Config, FlowDP3Config]

    @classmethod
    def load(cls, path: Path) -> "MockTask":
        task = read_yaml(path)
        camera = read_yaml(path.parent / task["camera"])
        pointcloud = read_yaml(path.parent / task["pointcloud"])
        fps = task["fps"]
        if not isinstance(fps, int) or not 0 < fps <= camera["fps"] or camera["fps"] % fps:
            raise ValueError("task fps must be a positive divisor of camera fps")
        policy = path.parent / task["policy"]
        base = read_yaml(policy)
        views = [
            make_policy_config(
                "flowdp3",
                num_points=pointcloud["num_points"],
                **base,
                **read_yaml(policy.with_name(f"flowdp3_{key}.yaml")),
            )
            for key in ("j7", "e10")
        ]
        if [cfg.action_key for cfg in views] != ["action_joint", "action_ee"]:
            raise ValueError("expected J7 and E10 in that order")
        return cls(
            task["task"],
            fps,
            PiperConfig(**read_yaml(path.parent / task["robot"])),
            camera,
            pointcloud,
            (views[0], views[1]),
        )

    def geometry(self) -> PointCloudPipeline:
        calibration = {key: value for key, value in self.camera.items() if key != "fps"}
        return PointCloudPipeline(**calibration, **self.pointcloud)


def record_mock(root: Path, task: MockTask, frames: int, episodes: int = 1) -> None:
    if frames < 2 or episodes < 1:
        raise ValueError("need at least two frames per episode and one episode")
    if root.exists():
        raise FileExistsError(f"will not overwrite {root}")
    geometry = task.geometry()
    width, height = task.camera["width"], task.camera["height"]
    dataset = LeRobotDataset.create(
        repo_id=REPO_ID,
        root=root,
        features=piper_features(width, height, geometry.num_points),
        fps=task.fps,
        use_videos=False,
        robot_type="piper_mock",
        video_backend="pyav",
    )
    try:
        with make_robot_from_config(task.robot) as robot:
            for ep in range(episodes):
                for i in range(frames):
                    timestamp_ns = round((ep * frames + i) * 1e9 / task.fps)
                    snapshot = mock_snapshot(timestamp_ns, width, height)
                    sample = robot.sample(timestamp_ns)
                    dataset.add_frame(
                        build_frame(snapshot, sample, geometry, task.robot.max_skew_ms, task.task)
                    )
                dataset.save_episode()
    finally:
        dataset.finalize()
    manifest = {
        "schema": "piper-s4-v0.1",
        "synthetic": True,
        "camera": task.camera,
        "pointcloud": task.pointcloud,
        "max_skew_ms": task.robot.max_skew_ms,
        "coordinates": "mock follower base in metres",
        "rotation": "first two columns, column-major",
        "targets": "synthetic joint target and synthetic FK of the same target",
    }
    (root / "meta/piper.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
