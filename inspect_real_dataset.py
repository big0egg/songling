#!/usr/bin/env python3
"""
真实实验数据集检查脚本。

默认读取 RealEnv 直接录制的未打包目录:
    real_world_dataset_record/<name>/replay_buffer.zarr

也可以读取打包后的 ReplayBuffer zarr，或 Robomimic 风格 hdf5/h5 文件。
只打印字段名称、形状、dtype，以及指定第 n 帧的数据内容；图像字段不显示，只打印摘要。

用法示例:
    python inspect_real_dataset.py
    python inspect_real_dataset.py -p real_world_dataset_record/data_record_test_20260522_noSlave -e 0 -f 3
    python inspect_real_dataset.py -p real_world_dataset_record/data_record_test_20260522_noSlave/replay_buffer.zarr -f 10
    python inspect_real_dataset.py -p data/robomimic/datasets/square/ph/image_abs.hdf5 -e 0 -f 3
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_DATASET_PATH = Path("real_world_dataset_record/data_record_test_20260522_Slave")
FLOAT_PRECISION = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="检查真实实验数据集字段、形状和指定帧内容。"
    )
    parser.add_argument(
        "-p",
        "--path",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=(
            "数据集路径。可以是未打包目录、replay_buffer.zarr 目录、"
            "打包后的 zarr 目录，或 hdf5/h5 文件。"
        ),
    )
    parser.add_argument(
        "-e",
        "--episode",
        type=int,
        default=None,
        help="按 episode 内局部帧读取。未指定时，zarr 使用全局帧索引；hdf5 默认 demo_0。",
    )
    parser.add_argument(
        "-f",
        "--frame",
        type=int,
        default=0,
        help="要查看的第 n 帧。配合 --episode 时表示该 episode 内的局部帧。",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=80,
        help="非图像数组最多打印多少个元素，避免终端被大数组刷屏。",
    )
    return parser.parse_args()


def resolve_dataset_path(path: Path) -> Path:
    path = path.expanduser()
    if not path.is_absolute():
        path = ROOT / path

    if path.is_dir() and (path / "replay_buffer.zarr").is_dir():
        return path / "replay_buffer.zarr"
    return path


def is_hdf5_path(path: Path) -> bool:
    return path.suffix.lower() in {".hdf5", ".h5"}


def is_image_like(name: str, value: np.ndarray) -> bool:
    lowered = name.lower()
    if "image" in lowered or "camera" in lowered:
        return True
    if value.ndim >= 3 and value.shape[-1] in (1, 3, 4):
        return True
    return False


def format_small_array(value: np.ndarray, max_items: int) -> str:
    arr = np.asarray(value)
    if arr.ndim == 0:
        return repr(arr.item())

    flat = arr.reshape(-1)
    if flat.size <= max_items:
        return np.array2string(
            arr,
            precision=FLOAT_PRECISION,
            suppress_small=True,
            max_line_width=10**9,
        )

    preview = np.array2string(
        flat[:max_items],
        precision=FLOAT_PRECISION,
        suppress_small=True,
        max_line_width=10**9,
    )
    return f"{preview} ... (只显示前 {max_items}/{flat.size} 个元素)"


def format_frame_value(name: str, value, max_items: int) -> str:
    arr = np.asarray(value)
    if is_image_like(name, arr):
        if arr.size == 0:
            return "图像/大数组摘要: empty"
        arr_float = arr.astype(np.float64, copy=False)
        return (
            "图像/大数组摘要: "
            f"shape={arr.shape}, dtype={arr.dtype}, "
            f"min={arr_float.min():.4f}, max={arr_float.max():.4f}, "
            f"mean={arr_float.mean():.4f}"
        )
    return format_small_array(arr, max_items=max_items)


def get_episode_ranges(episode_ends: np.ndarray) -> list[tuple[int, int]]:
    ranges = []
    for episode_idx, end_idx in enumerate(episode_ends):
        start_idx = 0 if episode_idx == 0 else int(episode_ends[episode_idx - 1])
        ranges.append((start_idx, int(end_idx)))
    return ranges


def clamp_index(idx: int, length: int, label: str) -> int:
    if length <= 0:
        raise ValueError(f"{label} 为空，无法读取。")
    clamped = min(max(idx, 0), length - 1)
    if clamped != idx:
        print(f"[WARN] {label} 索引 {idx} 越界，已夹到 {clamped}。")
    return clamped


def print_episode_info(episode_ends: np.ndarray) -> None:
    print(f"episode 数量: {len(episode_ends)}")
    print(f"总帧数: {int(episode_ends[-1]) if len(episode_ends) else 0}")
    print(f"episode_ends: {episode_ends.tolist()}")
    for episode_idx, (start, end) in enumerate(get_episode_ranges(episode_ends)):
        print(f"  episode {episode_idx}: global=[{start}, {end}), length={end - start}")


def sorted_keys(group) -> list[str]:
    return sorted(list(group.keys()))


def inspect_replay_buffer_zarr(path: Path, episode: int | None, frame: int, max_items: int) -> None:
    try:
        import zarr
    except ImportError as exc:
        raise RuntimeError("读取 replay_buffer.zarr 需要安装 zarr，请在项目环境中运行。") from exc

    root = zarr.open(str(path), mode="r")
    if "data" not in root or "meta" not in root or "episode_ends" not in root["meta"]:
        raise RuntimeError(f"不是有效的 ReplayBuffer zarr 结构: {path}")

    data_group = root["data"]
    meta_group = root["meta"]
    episode_ends = np.asarray(meta_group["episode_ends"][:], dtype=np.int64)
    total_frames = int(episode_ends[-1]) if len(episode_ends) else 0

    print("=" * 72)
    print("ReplayBuffer Zarr 数据集")
    print("=" * 72)
    print(f"路径: {path}")
    print_episode_info(episode_ends)

    print("\nmeta 字段:")
    for key in sorted_keys(meta_group):
        arr = meta_group[key]
        value_text = ""
        if np.prod(arr.shape) <= max_items:
            value_text = f", value={format_small_array(arr[:], max_items=max_items)}"
        print(f"  - {key}: shape={arr.shape}, dtype={arr.dtype}{value_text}")

    if total_frames == 0:
        print("\n数据集为空。")
        return

    if episode is None:
        global_frame = clamp_index(frame, total_frames, "全局帧")
        frame_desc = f"global_frame={global_frame}"
    else:
        episode = clamp_index(episode, len(episode_ends), "episode")
        start, end = get_episode_ranges(episode_ends)[episode]
        local_frame = clamp_index(frame, end - start, f"episode {episode} 局部帧")
        global_frame = start + local_frame
        frame_desc = (
            f"episode={episode}, local_frame={local_frame}, "
            f"global_frame={global_frame}, episode_range=[{start}, {end})"
        )

    print(f"\n选定帧: {frame_desc}")
    print("\ndata 字段:")
    for key in sorted_keys(data_group):
        arr = data_group[key]
        print(f"\n  - {key}: shape={arr.shape}, dtype={arr.dtype}, chunks={arr.chunks}")
        if arr.shape[0] <= global_frame:
            print(f"    frame[{global_frame}]: 不可用，字段长度只有 {arr.shape[0]}")
            continue
        value = arr[global_frame]
        print(f"    frame[{global_frame}]: {format_frame_value(key, value, max_items=max_items)}")


def walk_hdf5_datasets(group, prefix: str = "") -> Iterable[tuple[str, object]]:
    for key in sorted(group.keys()):
        item = group[key]
        name = f"{prefix}/{key}" if prefix else key
        if hasattr(item, "shape") and hasattr(item, "dtype"):
            yield name, item
        else:
            yield from walk_hdf5_datasets(item, name)


def hdf5_demo_names(h5_file) -> list[str]:
    if "data" not in h5_file:
        return []
    demo_group = h5_file["data"]
    names = [key for key in demo_group.keys() if key.startswith("demo")]
    return sorted(names, key=lambda x: int(x.split("_")[-1]) if "_" in x else x)


def inspect_hdf5(path: Path, episode: int | None, frame: int, max_items: int) -> None:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("读取 hdf5/h5 需要安装 h5py。") from exc

    with h5py.File(path, "r") as h5_file:
        demo_names = hdf5_demo_names(h5_file)

        print("=" * 72)
        print("HDF5 打包数据集")
        print("=" * 72)
        print(f"路径: {path}")

        if demo_names:
            episode_idx = 0 if episode is None else clamp_index(episode, len(demo_names), "demo")
            demo_name = demo_names[episode_idx]
            demo_group = h5_file["data"][demo_name]
            print(f"demo 数量: {len(demo_names)}")
            print(f"选定 demo: {demo_name} (episode={episode_idx})")
            datasets = list(walk_hdf5_datasets(demo_group, prefix=f"data/{demo_name}"))
        else:
            print("未发现 data/demo_* 结构，按普通 HDF5 递归检查。")
            datasets = list(walk_hdf5_datasets(h5_file))

        print(f"选定帧: frame={frame}")
        print("\n字段:")
        for name, dataset in datasets:
            print(f"\n  - {name}: shape={dataset.shape}, dtype={dataset.dtype}")
            if len(dataset.shape) == 0:
                value = dataset[()]
                print(f"    value: {format_frame_value(name, value, max_items=max_items)}")
                continue
            if dataset.shape[0] == 0:
                print("    frame: 不可用，字段为空")
                continue
            frame_idx = clamp_index(frame, dataset.shape[0], name)
            value = dataset[frame_idx]
            print(f"    frame[{frame_idx}]: {format_frame_value(name, value, max_items=max_items)}")


def main() -> None:
    args = parse_args()
    dataset_path = resolve_dataset_path(args.path)

    if not dataset_path.exists():
        raise FileNotFoundError(f"数据集路径不存在: {dataset_path}")

    if is_hdf5_path(dataset_path):
        inspect_hdf5(
            path=dataset_path,
            episode=args.episode,
            frame=args.frame,
            max_items=args.max_items,
        )
    else:
        inspect_replay_buffer_zarr(
            path=dataset_path,
            episode=args.episode,
            frame=args.frame,
            max_items=args.max_items,
        )


if __name__ == "__main__":
    main()
