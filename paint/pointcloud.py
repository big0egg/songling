"""Draw calibrated PiPER point clouds and true-length vectors from the same frame."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import plotting as style
    from .frames import Frame, Recording, dataset_frame
else:
    import plotting as style
    from frames import Frame, Recording, dataset_frame

MODES = ("01_raw", "02_fps", "03_overlay", "04_vectors")


def vector_indices(distance, count):
    if not 1 <= count <= len(distance):
        raise ValueError(f"矢量数应在 1 到 {len(distance)} 之间")
    order = np.argsort(distance, kind="stable")
    return order[np.linspace(0, len(order) - 1, count, dtype=int)]


def camera(frame, path=None, elev=34, azim=119):
    crop = frame.profile["crop"]
    lo = np.minimum(crop["lower"], frame.origin) - 0.025
    hi = np.maximum(crop["upper"], frame.origin) + 0.025
    params = {"limits": np.column_stack((lo, hi)).tolist(), "elev": elev, "azim": azim}
    if path:
        params = json.loads(Path(path).read_text())
    limits = np.array(params["limits"], dtype=float)
    if (
        limits.shape != (3, 2)
        or not np.isfinite(limits).all()
        or (limits[:, 0] >= limits[:, 1]).any()
        or not np.isfinite([params["elev"], params["azim"]]).all()
    ):
        raise ValueError("无效的相机范围或角度")
    if not in_view(np.vstack([frame.origin, frame.xyz]), limits).all():
        raise ValueError("展示范围必须包含矢量起点和全部采样点")
    return params


def in_view(points, limits):
    lo, hi = np.asarray(limits).T
    return ((points >= lo) & (points <= hi)).all(axis=1)


def ply(path, xyz, rgb):
    header = (
        "ply\nformat binary_little_endian 1.0\ncomment P02 base (m)\n"
        f"element vertex {len(xyz)}\nproperty float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    data = np.empty(len(xyz), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    data["xyz"], data["rgb"] = xyz, rgb
    with path.open("wb") as f:
        f.write(header.encode("ascii"))
        data.tofile(f)


def reference_label(frame):
    name = {"E": "控制器末端 E", "G": "抓取中心 G", "reference": "存档参考点"}[frame.reference]
    status = frame.profile["status"]
    return name if status in ("demonstration", "reviewed") else f"{name}  /  {status}"


def draw(ax, mode, frame, raw, indices, view, mapper):
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    style.axes3d(ax, **view)
    if mode == 0:
        points, rgb = raw
        ax.scatter(*points.T, c=rgb / 255, s=0.8, linewidths=0, rasterized=True, depthshade=False)
        return
    distance = frame.distance[:, 3]
    if mode == 1:
        ax.scatter(
            *frame.xyz.T,
            c=frame.xyz[:, 2],
            cmap="Blues",
            vmin=2 * view["limits"][2][0] - view["limits"][2][1],
            vmax=view["limits"][2][1],
            s=10,
            linewidths=0,
            depthshade=False,
        )
        return
    visible = indices if mode == 2 else np.arange(len(frame.xyz))
    starts = np.broadcast_to(frame.origin, (len(visible), 3))
    lines = np.stack([starts, frame.xyz[visible]], axis=1)
    ax.add_collection3d(
        Line3DCollection(
            lines,
            colors=mapper.to_rgba(distance[visible]),
            linewidths=0.95 if mode == 2 else 0.46,
            alpha=0.88 if mode == 2 else 0.72,
        )
    )
    ax.scatter(
        *frame.xyz.T, c=mapper.to_rgba(distance), s=9 if mode == 2 else 3, linewidths=0, depthshade=False
    )
    ax.scatter(
        *frame.origin,
        marker="*",
        s=158,
        color=style.RED,
        edgecolor="white",
        linewidth=0.8,
        zorder=20,
        depthshade=False,
    )


def static_figures(frame, raw, indices, view, out, dpi, dmax):
    from matplotlib import colors
    from matplotlib import pyplot as plt

    mapper = plt.cm.ScalarMappable(colors.Normalize(0, dmax), cmap="viridis")
    titles = [
        "原始点云   /   RGB 投影",
        f"采样点云   /   FPS  {len(frame.xyz)} 点",
        f"矢量叠加   /   {len(indices)} 条",
        f"完整矢量   /   {len(frame.xyz)} 条",
    ]
    ref = reference_label(frame)
    for modes, name in [([i], key) for i, key in enumerate(MODES)] + [(range(4), "comparison")]:
        grid = len(modes) == 4
        fig = plt.figure(figsize=(11.2, 11.2) if grid else (6.2, 6.2))
        head = "点云与末端矢量" if grid else titles[modes[0]]
        fig.text(0.045, 0.952 if grid else 0.926, head, size=17, weight="bold")
        fig.text(
            0.955,
            0.952 if grid else 0.926,
            f"P02    /    FRAME  {frame.meta['frame_index']:06d}",
            ha="right",
            color=style.MUTED,
            size=10,
        )
        if grid or modes[0] >= 2:
            fig.text(0.045, 0.923 if grid else 0.876, "★   " + ref, color=style.RED, size=10)
        for i in modes:
            if grid:
                x, y = 0.025 + (i % 2) * 0.49, 0.505 - (i // 2) * 0.41
                rect = [x, y + 0.031, 0.46, 0.366]
                fig.text(x + 0.23, y + 0.006, f"({chr(97 + i)})  {titles[i]}", ha="center", size=11)
            else:
                rect = [0.055, 0.117 if i >= 2 else 0.048, 0.89, 0.775 if i >= 2 else 0.88]
            ax = fig.add_axes(rect, projection="3d", computed_zorder=False)
            draw(ax, i, frame, raw, indices, view, mapper)
        if grid or modes[0] >= 2:
            bar = fig.add_axes([0.25, 0.052, 0.5, 0.011] if grid else [0.19, 0.083, 0.62, 0.017])
            fig.colorbar(mapper, cax=bar, orientation="horizontal", label="矢量长度 (m)")
            bar.tick_params(labelsize=8, length=2)
        style.save(fig, out / name, dpi)


def render(
    frame,
    output,
    *,
    vectors=32,
    dpi=220,
    html=True,
    export_ply=False,
    display_camera=None,
    elev=34,
    azim=119,
    distance_max=None,
):
    from matplotlib import pyplot as plt

    errors = frame.validate()
    view = camera(frame, display_camera, elev, azim)
    indices = vector_indices(frame.distance[:, 3], vectors)
    largest = float(frame.distance[:, 3].max())
    dmax = distance_max if distance_max is not None else np.ceil(largest * 20) / 20
    if not np.isfinite(dmax) or dmax < largest or not 50 <= dpi <= 1200:
        raise ValueError(f"色标上限必须覆盖最长矢量 {largest:.6f} m，DPI 范围为 50–1200")
    if html:
        from importlib.util import find_spec

        if find_spec("plotly") is None:
            raise RuntimeError("生成交互图需要 plotly，也可指定 --no-html")
    points, rgb, valid = frame.raw()
    mask = in_view(points, view["limits"])
    raw = points[mask], rgb[mask]
    out = style.output_dir(output)
    style.configure()
    static_figures(frame, raw, indices, view, out, dpi, dmax)
    if html:
        if __package__:
            from .interactive import write_viewer
        else:
            from interactive import write_viewer
        write_viewer(frame, raw, indices, view, dmax, reference_label(frame), out / "viewer.html")
    if export_ply:
        ply(out / "raw.ply", points, rgb)
        ply(out / "fps.ply", frame.xyz, (plt.get_cmap("viridis")(frame.distance[:, 3] / dmax)[:, :3] * 255))
    frame.save(out / "frame.npz")
    style.write_json(out / "camera.json", view)
    summary = dict(
        **frame.meta,
        coordinate_system="P02 base",
        units="m",
        reference=frame.reference,
        calibration_status=frame.profile["status"],
        origin_m=frame.origin.tolist(),
        raw_points=len(points),
        raw_in_view=int(mask.sum()),
        rgb_in_view=int((mask & valid).sum()),
        sampled_points=len(frame.xyz),
        vector_indices=indices.tolist(),
        distance_limits_m=[0.0, float(dmax)],
        max_errors=errors,
        camera=view,
        dpi=dpi,
    )
    style.write_json(out / "manifest.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description="PiPER 归档点云、矢量与交互图，无需启动设备")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--recording", type=Path, help="piper-raw-v3 录制目录")
    src.add_argument("--dataset", type=Path, help="已导出的 PiPER v0.3 LeRobot 目录")
    src.add_argument("--frame-data", type=Path, help="缓存的 frame.npz")
    p.add_argument("--episode", type=int, default=0, help="仅适用于 --dataset")
    p.add_argument("--frame", type=int, help="从 0 开始的采样序号")
    p.add_argument("--vectors", type=int, default=32)
    p.add_argument("--display-camera", type=Path)
    p.add_argument("--elev", type=float, default=34)
    p.add_argument("--azim", type=float, default=119)
    p.add_argument("--distance-max", type=float, help="跨帧共用色标上限，单位 m")
    p.add_argument("--dpi", type=int, default=220)
    p.add_argument("--no-html", action="store_true")
    p.add_argument("--export-ply", action="store_true")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    if args.frame_data and args.frame is not None:
        p.error("缓存已指定帧，不能再传 --frame")
    if not args.frame_data and (args.frame is None or args.frame < 0):
        p.error("请选择非负的 --frame")
    if args.episode < 0 or (args.episode and not args.dataset):
        p.error("--episode 仅适用于数据集，且需要非负值")
    try:
        if args.recording:
            frame = Recording(args.recording).frame(args.frame)
        elif args.dataset:
            frame = dataset_frame(args.dataset, args.episode, args.frame)
        else:
            frame = Frame.load(args.frame_data)
        result = render(
            frame,
            args.output_dir,
            vectors=args.vectors,
            dpi=args.dpi,
            html=not args.no_html,
            export_ply=args.export_ply,
            display_camera=args.display_camera,
            elev=args.elev,
            azim=args.azim,
            distance_max=args.distance_max,
        )
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as exc:
        p.error(str(exc))
    print(f"帧 {result['frame_index']} · 基准 {result['reference']} · {result['sampled_points']} 点 · {args.output_dir}")


if __name__ == "__main__":
    main()
