"""Build PiPER frame payloads for browser playback or a self-contained HTML file."""

import argparse
import base64
import json
import os
import sys
import tempfile
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paint.frames import dataset_frames, read_json
from visual.episodes import INFERENCE, RUNS, Episode, dataset_actions, joint_state

HERE = Path(__file__).resolve().parent
# Near -> far, reused by the distance legend in the page.
PALETTE = ["#ff7147", "#ffcc57", "#56d997", "#20c3dc", "#4569df", "#54388c"]


class DepthOverlay:
    """Forward-project native Z16 pixels into the RGB image, resolving occlusion by nearest Z."""

    def __init__(self, camera, near, far):
        d, c = camera["depth"], camera["color"]
        v, u = np.indices((d["height"], d["width"]), dtype=np.float32)
        rays = np.stack(((u - d["cx"]) / d["fx"], (v - d["cy"]) / d["fy"], np.ones_like(u)))
        t = np.asarray(camera["T_C_D"], dtype=np.float32)
        self.rx, self.ry, self.rz = t[:3, :3] @ rays.reshape(3, -1)
        self.offset = t[:3, 3]
        self.scale = camera["depth_scale_m"]
        self.c = c
        self.half_x = max(0.5, c["fx"] / d["fx"] / 2)
        self.half_y = max(0.5, c["fy"] / d["fy"] / 2)
        stops = np.array([list(bytes.fromhex(color[1:])) for color in PALETTE])
        z = np.arange(65536) / 1000
        self.lut = np.stack(
            [np.interp(z, np.linspace(near, far, len(stops)), channel) for channel in stops.T],
            axis=-1,
        ).astype(np.uint8)

    def align_mm(self, depth):
        """Rasterize a source pixel's footprint to avoid a grid of holes on the narrower RGB FOV."""
        c = self.c
        w, h = c["width"], c["height"]
        z = depth.reshape(-1).astype(np.float32) * self.scale
        x0, y0, z0 = self.offset
        depth_c = self.rz * z + z0
        denom = np.where(depth_c > 0, depth_c, 1)
        px = c["fx"] * (self.rx * z + x0) / denom + c["cx"]
        py = c["fy"] * (self.ry * z + y0) / denom + c["cy"]
        valid = (
            (z > 0)
            & (depth_c > 0)
            & (px >= -self.half_x)
            & (px < w + self.half_x)
            & (py >= -self.half_y)
            & (py < h + self.half_y)
        )
        px, py, depth_c = px[valid], py[valid], depth_c[valid]
        left = np.ceil(px - self.half_x).astype(np.int32)
        top = np.ceil(py - self.half_y).astype(np.int32)
        result = np.full(w * h, np.inf, np.float32)
        for dy in range(int(np.ceil(2 * self.half_y))):
            v = top + dy
            y_ok = (v >= 0) & (v < h) & (v < py + self.half_y)
            for dx in range(int(np.ceil(2 * self.half_x))):
                u = left + dx
                mask = y_ok & (u >= 0) & (u < w) & (u < px + self.half_x)
                np.minimum.at(result, v[mask] * w + u[mask], depth_c[mask])
        result[~np.isfinite(result)] = 0
        return np.rint(result.reshape(h, w) * 1000).clip(0, 65535).astype(np.uint16)

    def pair(self, rgb, depth):
        aligned = self.align_mm(depth)
        combined = np.empty((rgb.shape[0], 2 * rgb.shape[1], 3), dtype=np.uint8)
        combined[:, : rgb.shape[1]] = rgb
        overlay = combined[:, rgb.shape[1] :]
        overlay[:] = (rgb.astype(np.uint16) * 38 + self.lut[aligned].astype(np.uint16) * 62) // 100
        overlay[aligned == 0] = 0
        buf = BytesIO()
        Image.fromarray(combined).save(buf, "JPEG", quality=90)
        return base64.b64encode(buf.getbuffer()).decode("ascii")


def encode(data):
    # Never allow metadata (including an episode name) to close the embedded JSON element.
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )


def template():
    page = (HERE / "player.html.in").read_text(encoding="utf-8")
    page = page.replace("/*STYLE*/", (HERE / "player.css").read_text(encoding="utf-8"))
    return page.replace("/*SCRIPT*/", (HERE / "player.js").read_text(encoding="utf-8"))


def pack(align, rgb, depth, frame, error):
    payload = {"pair": align.pair(rgb, depth)}
    if error:
        payload["cloudError"] = error
    else:
        # Keep the original order of XYZ and the four vector channels.
        data = np.column_stack([frame.xyz, frame.distance]).astype("<f4", copy=False)
        payload.update(
            raw=frame.meta["frame_index"],
            o=frame.origin.tolist(),
            points=base64.b64encode(data.tobytes()).decode("ascii"),
        )
    return payload


def metadata(profile, near, far, **info):
    crop = profile["crop"]
    reference = "G" if profile["status"] in ("demonstration", "reviewed") else "reference"
    if profile.get("tcp", {}).get("method") == "diagnostic_E_only":
        reference = "E"
    return dict(
        status=profile["status"],
        calibration=profile["calibration_id"],
        n=crop.get("num_points", 512),
        near=near,
        far=far,
        palette=PALETTE,
        reference=reference,
        lo=crop["lower"],
        hi=crop["upper"],
        **info,
    )


class Playback:
    """One episode index, reusable projection tables and lazily rendered frames."""

    def __init__(self, root, *, near=0.2, far=1.0, **options):
        self.episode = Episode(root, **options)
        ep = self.episode
        self.frames = ep.frames
        self.align = DepthOverlay(ep.profile["camera"], near, far)
        self.meta = metadata(ep.profile, near, far, dataset=None, **ep.info)
        self.meta.update(count=len(self.frames), gaps=sum("error" in f for f in self.frames))
        # A constant colour scale and camera extent across the timeline, without decoding all images.
        origins = [ep.rows[f["i"]]["state"][12:15] for f in self.frames if f.get("state") is not None]
        low, high = np.array(self.meta["lo"]), np.array(self.meta["hi"])
        if origins:
            low = np.minimum(low, np.min(origins, axis=0))
            high = np.maximum(high, np.max(origins, axis=0))
        self.meta.update(
            lo=low.tolist(),
            hi=high.tolist(),
            maxDistance=float(np.ceil(np.linalg.norm(high - low) * 20) / 20),
        )

    def payload(self, offset):
        item = self.frames[offset]
        if "error" in item:
            return {}
        return pack(self.align, *self.episode.read(item["i"]))

    def items(self):
        for offset, item in enumerate(self.frames):
            yield item | self.payload(offset)


def dataset_items(root, episode, start, stop, near, far, meta):
    """Stream a single PiPER v0.3 trajectory, keeping the original recording indices."""
    manifest = read_json(root / "meta/piper.json")
    segments = manifest["segments"]
    if not 0 <= episode < len(segments):
        raise ValueError(f"数据集只有 {len(segments)} 条轨迹，编号从 0 开始")
    size = segments[episode]["length"]
    end = size if stop is None else stop
    if not 0 <= start < end <= size:
        raise ValueError(f"轨迹 {episode} 只有 {size} 帧，请检查起止序号")
    it = dataset_frames(root, episode, start, end)
    actions = dataset_actions(root, episode, start, end)
    profile = manifest["calibration"]
    align = DepthOverlay(profile["camera"], near, far)
    low, high = (np.asarray(profile["crop"][k], float) for k in ("lower", "upper"))
    max_distance = 0.0
    previous = None
    for i in range(start, end):
        frame = next(it, None)
        if frame is None or frame.meta["dataset_frame"] != i:
            raise ValueError(f"导出轨迹帧序号不连续，期望 {i}")
        frame.validate()
        stamp = frame.meta["frame_timestamp_ns"]
        if i == start:
            first = stamp
            meta.update(
                metadata(
                    profile,
                    near,
                    far,
                    kind="dataset",
                    episode=frame.meta["episode_id"],
                    dataset=episode,
                    count=end - start,
                    gaps=0,
                )
            )
        elif stamp <= previous:
            raise ValueError(f"第 {i} 帧时间戳回退或重复")
        if meta["episode"] != frame.meta["episode_id"] or meta["n"] != len(frame.xyz):
            raise ValueError(f"第 {i} 帧点数或轨迹来源变化")
        previous = stamp
        low = np.minimum(low, frame.origin)
        high = np.maximum(high, frame.origin)
        max_distance = max(max_distance, float(frame.distance[:, 3].max()))
        yield dict(
            i=i,
            t=round((stamp - first) / 1e6, 6),
            state=joint_state(frame.state.tolist()),
            action=actions.get(i),
            **pack(align, frame.rgb, frame.depth, frame, None),
        )
    if next(it, None) is not None:
        raise ValueError("导出轨迹帧序号重复")
    meta.update(
        lo=low.tolist(),
        hi=high.tolist(),
        maxDistance=float(np.ceil(max_distance * 20) / 20),
    )


def generate(
    root,
    output,
    *,
    dataset=False,
    episode=0,
    start=0,
    stop=None,
    near=0.2,
    far=1.0,
    workspace=None,
):
    root, output = Path(root), Path(output)
    if output.suffix.lower() != ".html" or not (0 < near < far <= 65.535):
        raise ValueError("需要 .html 输出文件和有效的深度范围 0 < near < far ≤ 65.535 m")
    if output.exists():
        raise FileExistsError(f"输出文件已存在，请换用新文件名 {output}")
    prefix, suffix = template().split("<!--FRAMES-->")
    if dataset:
        meta = {}
        items = dataset_items(root, episode, start, stop, near, far, meta)
    else:
        playback = Playback(root, workspace=workspace, start=start, stop=stop, near=near, far=far)
        meta, items = playback.meta, playback.items()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "player.html"
        with staging.open("w", encoding="utf-8") as file:
            file.write(prefix)
            for offset, item in enumerate(items):
                file.write(("," if offset else "") + encode(item) + "\n")
            if meta["gaps"] == meta["count"]:
                raise ValueError("所选范围内没有有效的观测帧")
            file.write(suffix.replace("<!--META-->", encode(meta), 1))
        os.link(staging, output)
    return meta


def main():
    parser = argparse.ArgumentParser(description="PiPER 录制和推理回放。无参数时启动本机播放器。")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--recording", type=Path, help="piper-raw-v3 原始录制目录")
    source.add_argument("--inference", type=Path, help="piper-execution-v1 推理归档目录")
    source.add_argument("--dataset", type=Path, help="含 meta/piper.json 的 LeRobot 数据集")
    parser.add_argument("--episode", type=int, default=0, help="数据集中的轨迹序号")
    parser.add_argument("--start", type=int, default=0, help="起始帧，含")
    parser.add_argument("--stop", type=int, help="结束帧，不含")
    parser.add_argument("--near", type=float, default=0.2)
    parser.add_argument("--far", type=float, default=1.0)
    parser.add_argument("--workspace", type=Path, help="推理对应的 workspace.json")
    parser.add_argument("--output", type=Path, help="新建的 .html 文件")
    parser.add_argument("--serve", action="store_true", help="按需读取，免导出 HTML")
    parser.add_argument("--runs-root", type=Path, default=RUNS)
    parser.add_argument("--inference-root", type=Path, default=INFERENCE)
    parser.add_argument("--port", type=int, default=8765, help="本机端口，0 表示自动分配")
    parser.add_argument("--open", action=argparse.BooleanOptionalAction, default=None, help="打开浏览器")
    args = parser.parse_args()
    if not args.dataset and args.episode:
        parser.error("--episode 只适用于 --dataset")
    if not (0 < args.near < args.far <= 65.535 and 0 <= args.port <= 65535):
        parser.error("请检查深度范围和端口")
    root = args.recording or args.inference or args.dataset
    options = {
        "start": args.start,
        "stop": args.stop,
        "near": args.near,
        "far": args.far,
        "workspace": args.workspace,
    }
    try:
        if args.serve or root is None:
            if args.dataset or args.output:
                parser.error("导出 HTML 请指定数据源，并去掉 --serve")
            if root is None and (args.start or args.stop is not None):
                parser.error("指定帧范围时需要指定一条轨迹")
            from visual.server import serve

            serve(args, root, options)
            return
        filename = f"{root.resolve().name}_{args.episode:04d}_{args.start}-{args.stop or 'end'}.html"
        if args.inference:
            filename = "inference_" + filename
        output = args.output or HERE / "outputs" / filename
        result = generate(root, output, dataset=bool(args.dataset), episode=args.episode, **options)
    except (ValueError, KeyError, OSError, IndexError, ImportError) as exc:
        parser.error(str(exc))
    print(f"{result['count']} 帧，{result['gaps']} 个无效时刻，每帧 {result['n']} 点")
    print(output.resolve().as_uri())
    if args.open:
        import webbrowser

        webbrowser.open(output.resolve().as_uri())


if __name__ == "__main__":
    main()
