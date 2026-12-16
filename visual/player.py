"""Create a self-contained four-view player from one existing PiPER trajectory."""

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

from paint.frames import Recording, dataset_frames, read_json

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
            [np.interp(z, np.linspace(near, far, len(stops)), channel) for channel in stops.T], axis=-1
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


def samples(root, dataset, episode, start, stop):
    """Yield slot number, timestamp, frame or gap, and the archived reason."""
    if dataset:
        manifest = read_json(root / "meta/piper.json")
        segments = manifest["segments"]
        if not 0 <= episode < len(segments):
            raise ValueError(f"数据集只有 {len(segments)} 条轨迹，编号从 0 开始")
        size = segments[episode]["length"]
        end = size if stop is None else stop
        if not 0 <= start < end <= size:
            raise ValueError(f"轨迹 {episode} 只有 {size} 帧，请检查起止序号")
        it = dataset_frames(root, episode, start, end)
        for i in range(start, end):
            frame = next(it, None)
            if frame is None or frame.meta["dataset_frame"] != i:
                raise ValueError(f"导出轨迹帧序号不连续，期望 {i}")
            yield i, frame.meta["frame_timestamp_ns"], frame, None
        if next(it, None) is not None:
            raise ValueError("导出轨迹帧序号重复")
        return

    rec = Recording(root)
    end = len(rec.rows) if stop is None else stop
    if not 0 <= start < end <= len(rec.rows):
        raise ValueError(f"录制有 {len(rec.rows)} 个采样时刻，请检查起止序号")
    for i in range(start, end):
        row = rec.rows[i]
        if not all(row[k] for k in ("observation_valid", "feedback_valid", "pointcloud_valid")):
            yield (
                i,
                row.get("frame_timestamp_ns") or row["planned_ns"],
                None,
                row.get("observation_error") or "无效观测",
            )
        else:
            yield i, row["frame_timestamp_ns"], rec.frame(i), None


def encode(data):
    # Never allow metadata (including an episode name) to close the embedded JSON element.
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )


def generate(root, output, *, dataset=False, episode=0, start=0, stop=None, near=0.2, far=1.0):
    root, output = Path(root), Path(output)
    if output.suffix.lower() != ".html" or not (0 < near < far <= 65.535):
        raise ValueError("需要 .html 输出文件和有效的深度范围 0 < near < far ≤ 65.535 m")
    if output.exists():
        raise FileExistsError(f"输出文件已存在，请换用新文件名 {output}")
    template = (HERE / "player.html.in").read_text(encoding="utf-8")
    prefix, suffix = template.split("<!--FRAMES-->")
    prefix = prefix.replace("/*STYLE*/", (HERE / "player.css").read_text(encoding="utf-8"))
    suffix = suffix.replace("/*SCRIPT*/", (HERE / "player.js").read_text(encoding="utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    meta = None
    first = previous = None
    count = gaps = 0
    max_distance = 0.0
    low = np.full(3, np.inf)
    high = -low
    # Stream the large frame payloads to disk and publish only after all validation succeeds.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "player.html"
        with staging.open("w", encoding="utf-8") as file:
            file.write(prefix)
            for i, stamp, frame, error in samples(root, dataset, episode, start, stop):
                if first is None:
                    first = stamp
                if previous is not None and stamp <= previous:
                    raise ValueError(f"第 {i} 帧时间戳回退或重复")
                previous = stamp
                item = {"i": i, "t": round((stamp - first) / 1e6, 6)}
                if frame is None:
                    gaps += 1
                    item["error"] = error
                else:
                    frame.validate()
                    p = frame.profile
                    if meta is None:
                        align = DepthOverlay(p["camera"], near, far)
                        low, high = (np.asarray(p["crop"][k], float) for k in ("lower", "upper"))
                        meta = {
                            "episode": frame.meta["episode_id"],
                            "reference": frame.reference,
                            "status": p["status"],
                            "calibration": p["calibration_id"],
                            "n": len(frame.xyz),
                            "near": near,
                            "far": far,
                            "palette": PALETTE,
                            "dataset": episode if dataset else None,
                        }
                    if (
                        meta["calibration"] != p["calibration_id"]
                        or len(frame.xyz) != meta["n"]
                        or meta["episode"] != frame.meta["episode_id"]
                    ):
                        raise ValueError(f"第 {i} 帧标定、点数或轨迹来源变化")
                    low = np.minimum(low, frame.origin)
                    high = np.maximum(high, frame.origin)
                    max_distance = max(max_distance, float(frame.distance[:, 3].max()))
                    # Copy the stored XYZ and all four vector channels in their original order.
                    data = np.column_stack([frame.xyz, frame.distance]).astype("<f4", copy=False)
                    item.update(
                        raw=frame.meta["frame_index"],
                        o=frame.origin.tolist(),
                        points=base64.b64encode(data.tobytes()).decode("ascii"),
                        pair=align.pair(frame.rgb, frame.depth),
                    )
                file.write(("," if count else "") + encode(item) + "\n")
                count += 1
            if not meta:
                raise ValueError("所选范围内没有有效的观测帧")
            meta.update(
                count=count,
                gaps=gaps,
                lo=low.tolist(),
                hi=high.tolist(),
                maxDistance=float(np.ceil(max_distance * 20) / 20),
            )
            file.write(suffix.replace("<!--META-->", encode(meta), 1))
        os.link(staging, output)
    return meta


def main():
    parser = argparse.ArgumentParser(description="导出可离线播放的 PiPER 四画面 HTML")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--recording", type=Path, help="piper-raw-v3 原始录制目录")
    source.add_argument("--dataset", type=Path, help="含 meta/piper.json 的 LeRobot 数据集")
    parser.add_argument("--episode", type=int, default=0, help="数据集中的轨迹序号")
    parser.add_argument("--start", type=int, default=0, help="起始帧，含")
    parser.add_argument("--stop", type=int, help="结束帧，不含")
    parser.add_argument("--near", type=float, default=0.2)
    parser.add_argument("--far", type=float, default=1.0)
    parser.add_argument("--output", type=Path, help="新建的 .html 文件")
    parser.add_argument("--open", action="store_true", help="生成后用默认浏览器打开")
    args = parser.parse_args()
    if args.recording and args.episode:
        parser.error("--episode 只适用于 --dataset")
    root = args.recording or args.dataset
    filename = f"{root.resolve().name}_{args.episode:04d}_{args.start}-{args.stop or 'end'}.html"
    output = args.output or HERE / "outputs" / filename
    try:
        result = generate(
            root,
            output,
            dataset=bool(args.dataset),
            episode=args.episode,
            start=args.start,
            stop=args.stop,
            near=args.near,
            far=args.far,
        )
    except (ValueError, KeyError, OSError, IndexError) as exc:
        parser.error(str(exc))
    print(f"{result['count']} 帧，{result['gaps']} 个无效时刻，每帧 {result['n']} 点")
    print(output.resolve().as_uri())
    if args.open:
        import webbrowser

        webbrowser.open(output.resolve().as_uri())


if __name__ == "__main__":
    main()
