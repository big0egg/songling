"""Stable project task IDs, independent of LeRobot's dataset-local task_index."""

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_TASKS = Path("configs/tasks.yaml")
RUNS_ROOT = Path("data/runs")
DATASETS_ROOT = Path("data/datasets")
REAL_REPO_ID = "songling/piper_v03"


@dataclass(frozen=True)
class PiperTask:
    task_id: int
    name: str
    description: str

    def __post_init__(self) -> None:
        if type(self.task_id) is not int or not 0 <= self.task_id < 2**63:
            raise ValueError("task_id must be a non-negative int64")
        if not isinstance(self.name, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", self.name):
            raise ValueError(f"invalid task name for task_id {self.task_id}")
        if not isinstance(self.description, str) or not self.description.strip():
            raise ValueError(f"missing task description for task_id {self.task_id}")

    @property
    def directory(self) -> str:
        return f"task_{self.task_id:03d}_{self.name}"

    @classmethod
    def from_recording(cls, meta: dict) -> "PiperTask | None":
        # Earlier archives only have a task description. Never guess an ID from their path.
        if "task_id" not in meta and "task_name" not in meta:
            return None
        return cls(meta.get("task_id"), meta.get("task_name"), meta["config"]["task"])


class _TaskLoader(yaml.SafeLoader):
    """Reject repeated YAML keys instead of silently overwriting an existing ID."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError("duplicate key in task configuration")
        return mapping


def load_task(task_id: int, path: Path = DEFAULT_TASKS) -> tuple[PiperTask, dict]:
    data = yaml.load(path.read_text(encoding="utf-8"), Loader=_TaskLoader)
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), dict):
        raise ValueError(f"expected a tasks mapping in {path}")
    tasks = {}
    for key, entry in data["tasks"].items():
        if not isinstance(entry, dict):
            raise ValueError(f"invalid task entry {key!r}")
        tasks[key] = PiperTask(key, entry.get("name"), entry.get("description"))
    if type(task_id) is not int or task_id not in tasks:
        raise ValueError(f"unknown task_id {task_id}, available IDs: {sorted(tasks)}")
    return tasks[task_id], data["recording"]
