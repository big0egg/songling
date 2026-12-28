"""Offline comparison of voxel filtering and full-workspace FPS on a single RGB-D frame."""

import argparse
import base64
import webbrowser
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from lerobot.processor.piper_geometry import farthest_points
from PIL import Image

from paint.frames import transform
from visual.episodes import Episode, geometry
from visual.player import encode

HERE = Path(__file__).resolve().parent
SIZES_MM = (4, 6, 8)
FPS_POINTS = 2048


def _crop(depth, pipeline):
    if depth.dtype != np.uint16 or depth.shape != pipeline.rays.shape[:2]:
        raise ValueError("需要与标定尺寸一致的 Z16 深度图")
    xyz = (
        pipeline.rays * (depth.astype(np.float32) * pipeline.depth_scale)[..., None]
        + pipeline.origin
    )
    inside = ((xyz >= pipeline.lower) & (xyz <= pipeline.upper)).all(axis=-1)
    cloud = xyz[(depth > 0) & inside]
    if not len(cloud):
        raise ValueError("工作区内没有有效深度点")
    return cloud


def compare(depth, profile):
    """Expose the CPU pipeline's intermediate clouds without changing the archive or the pipeline."""
    cloud = None
    results = {}
    for mm in SIZES_MM:
        settings = dict(profile["crop"], voxel_size=mm / 1000, num_points=FPS_POINTS)
        pipeline = geometry(dict(profile, crop=settings))
        if cloud is None:
            cloud = _crop(depth, pipeline)

        # Keep the first real point in each cell, in the same order as PointCloudPipeline.
        cells = np.floor((cloud - pipeline.lower) / pipeline.voxel_size).astype(
            np.int64
        )
        ids = np.ravel_multi_index(cells.T, pipeline.grid_shape)
        candidates = cloud[np.unique(ids, return_index=True)[1]]
        fps = (
            farthest_points(candidates, FPS_POINTS)
            if len(candidates) >= FPS_POINTS
            else None
        )
        results[mm] = candidates, fps
    return cloud, results


def projection(points, color_from_base, intr, blue):
    """Only the display is limited to the colour field of view. Counts include the whole workspace."""
    xyz = transform(points, color_from_base)
    xyz = xyz[xyz[:, 2] > 0]
    uv = xyz[:, :2] / xyz[:, 2:] * [intr["fx"], intr["fy"]] + [intr["cx"], intr["cy"]]
    u, v = np.rint(uv).astype(np.int64).T
    valid = (u >= 0) & (u < intr["width"]) & (v >= 0) & (v < intr["height"])
    # Subpixel coordinates use canvas pixel centres. The third value is a display-only colour flag.
    values = np.column_stack((uv[valid] + 0.5, blue[v[valid], u[valid]])).astype("<f4")
    return {
        "total": len(points),
        "data": base64.b64encode(values.tobytes()).decode("ascii"),
    }


def _payload(episode, regions, blue_only):
    frame = episode.frames[0]["i"]
    if episode.frames[0].get("error"):
        raise ValueError(f"第 {frame} 帧不可用，{episode.frames[0]['error']}")
    rgb, depth, _, _ = episode.read(frame)
    h, w = rgb.shape[:2]
    boxes = []
    for label, *bounds in regions:
        x0, y0, x1, y1 = map(int, bounds)
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError(
                f"{label} 矩形超出图像，请检查 0 ≤ x0 < x1 ≤ {w}，0 ≤ y0 < y1 ≤ {h}"
            )
        boxes.append([label, [x0, y0, x1, y1]])
    boxes.append(["全图", [0, 0, w, h]])

    cloud, results = compare(depth, episode.profile)
    cam = episode.profile["camera"]
    color_from_base = np.asarray(cam["T_C_D"]) @ np.linalg.inv(episode.profile["T_B_D"])
    hue, saturation, value = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    blue = (hue >= 100) & (hue <= 134) & (saturation > 98) & (value >= 32)

    def project(points):
        return (
            projection(points, color_from_base, cam["color"], blue)
            if points is not None
            else None
        )

    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return {
        "episode": episode.info["episode"],
        "kind": "推理" if episode.execution else "录制",
        "frame": frame,
        "regions": boxes,
        "blue": blue_only,
        "image": base64.b64encode(buf.getvalue()).decode("ascii"),
        "crop": project(cloud),
        "target": FPS_POINTS,
        "sizes": [
            {"mm": mm, "voxel": project(voxel), "fps": project(fps)}
            for mm, (voxel, fps) in results.items()
        ],
    }


def generate(
    root, frame, *, workspace=None, regions=(), blue_only=False, output=None, kind=None
):
    episode = Episode(root, workspace=workspace, start=frame, stop=frame + 1)
    if kind and kind != episode.info["kind"]:
        raise ValueError("轨迹类型与指定的录制或推理选项不符")
    data = _payload(episode, regions, blue_only)
    page = (HERE / "voxel.html.in").read_text(encoding="utf-8")
    page = page.replace("/*SCRIPT*/", (HERE / "voxel.js").read_text(encoding="utf-8"))
    page = page.replace("<!--DATA-->", encode(data))
    if output is None:
        stem = f"voxel_{episode.info['kind']}_{episode.root.parent.name}_{episode.root.name}_{frame:06d}"
        output = HERE / "outputs" / f"{stem}.html"
        counter = 1
        while output.exists():
            counter += 1
            output = output.with_name(f"{stem}_{counter}.html")
    output = Path(output)
    if output.suffix.lower() != ".html":
        raise ValueError("输出文件需要 .html 后缀")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(page)
    return output


def main():
    parser = argparse.ArgumentParser(
        description="离线比较 4、6、8 mm 体素过滤与全工作区 FPS 2048 点"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--inference", type=Path, help="推理归档目录")
    source.add_argument("--recording", type=Path, help="原始录制目录")
    parser.add_argument("--frame", type=int, default=0, help="原始帧号，从 0 开始")
    parser.add_argument("--workspace", type=Path, help="推理对应的 workspace.json")
    parser.add_argument(
        "--roi",
        nargs=5,
        action="append",
        default=[],
        metavar=("名称", "X0", "Y0", "X1", "Y1"),
        help="预设 RGB 像素区域，可重复指定，右下边界不含",
    )
    parser.add_argument(
        "--blue", action="store_true", help="初始只显示蓝色区域的点，可在页面取消"
    )
    parser.add_argument("--output", type=Path, help="新建的离线 .html 文件")
    parser.add_argument("--open", action="store_true", help="生成后打开浏览器")
    args = parser.parse_args()
    if args.workspace and args.recording:
        parser.error("录制使用归档自带的标定，--workspace 仅适用于推理")
    try:
        path = generate(
            args.inference or args.recording,
            args.frame,
            workspace=args.workspace,
            regions=args.roi,
            blue_only=args.blue,
            output=args.output,
            kind="inference" if args.inference else "recording",
        )
    except (OSError, ValueError, KeyError, IndexError) as exc:
        parser.error(str(exc))
    print(path.resolve().as_uri())
    if args.open:
        webbrowser.open(path.resolve().as_uri())


if __name__ == "__main__":
    main()
