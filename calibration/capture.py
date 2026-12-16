"""Manual D435i + passive P02 snapshots. Only --interface on a silent, already active bus."""

import argparse
import gzip
import json
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import solve as cal
    from .d435i import camera
    from .passive import check_link, listen, read_link, stationary_pose
else:
    import solve as cal
    from d435i import camera
    from passive import check_link, listen, read_link, stationary_pose


def snapshot(pipe, detector, meta: dict, link, baseline: dict) -> tuple:
    # Start a bounded receive-only window. Acquire a new frameset well inside it.
    interface = meta["interface"]
    check_link(baseline, link(interface))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(listen, interface)
        target = time.monotonic() + 0.4
        while True:
            frames = pipe.wait_for_frames(2000)
            received = time.time_ns()
            if time.monotonic() >= target:
                break
        log = pending.result()
    tx_delta = check_link(baseline, link(interface))
    color, depth = frames.get_color_frame(), frames.get_depth_frame()
    if not color or not depth:
        raise ValueError("缺少同组 RGB 或 Z16")
    domain = str(color.get_frame_timestamp_domain()).split(".")[-1]
    if (
        domain not in ("global_time", "system_time")
        or depth.get_frame_timestamp_domain() != color.get_frame_timestamp_domain()
    ):
        raise ValueError("RGB-D 时钟未映射至主机时基")
    color_ns, depth_ns = (round(f.get_timestamp() * 1e6) for f in (color, depth))
    if (
        abs(color_ns - depth_ns) > 10_000_000
        or abs(time.time_ns() - received) > 2_000_000_000
    ):
        raise ValueError("RGB-D 时间差或主机时间变化过大")
    rgb = np.array(color.get_data(), copy=True)
    z16 = np.array(depth.get_data(), copy=True)
    if (
        rgb.shape != (480, 640, 3)
        or rgb.dtype != np.uint8
        or z16.shape != (480, 640)
        or z16.dtype != np.uint16
        or not z16.any()
    ):
        raise ValueError("图像格式异常或无有效深度")
    corners, ids, *_ = detector.detectBoard(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if ids is None:
        raise ValueError("没有识别到标定板")
    ids, uv = ids.ravel(), corners.reshape(-1, 2)
    _, rms = cal.board_pose(cal.make_board(meta["board"]), meta["color"], ids, uv)
    sample = stationary_pose(log, interface, color_ns, received)
    sample.update(
        ids=ids.tolist(),
        pixels=uv.tolist(),
        pnp_rms_px=rms,
        clock=domain,
        color_ns=color_ns,
        depth_ns=depth_ns,
        received_ns=received,
        tx_delta=tx_delta,
        color_frame=color.get_frame_number(),
        depth_frame=depth.get_frame_number(),
    )
    return sample, rgb, z16, log


def store(root: Path, row: dict, rgb, z16, log: str) -> None:
    folder = root / row["id"]
    folder.mkdir()
    for name, image in (("rgb", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)), ("depth", z16)):
        if not cv2.imwrite(str(folder / f"{name}.png"), image):
            raise OSError(f"写入 {name} 失败")
    with gzip.open(folder / "silent.log.gz", "xt", encoding="ascii") as f:
        f.write(log)
    cal.save_json(folder / "sample.json", row)  # Commit marker written last.


def quick_check(meta: dict, rows: list[dict]) -> str:
    """Do not use any held-out views or export the diagnostic estimate."""
    try:
        result = cal.solve(meta, rows, pilot=True)
    except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        return f"试算未完成：{exc}"
    worst = result["fit_summary"]
    mm, deg = worst["mount_error_mm"], worst["mount_error_deg"]
    review = (
        "请复核夹持、位姿和时序"
        if mm["maximum"] > 5 or deg["maximum"] > 1
        else "仍需独立验证"
    )
    return (
        f"仅拟合组试算，板相对末端最大偏差 {mm['maximum']:.2f} mm（{mm['worst_id']}）"
        f" / {deg['maximum']:.2f}°（{deg['worst_id']}）。{review}"
    )


def interact(window, pipe, meta: dict, root: Path, link, baseline: dict) -> int:
    import tkinter as tk

    from PIL import Image, ImageTk

    detector = cv2.aruco.CharucoDetector(cal.make_board(meta["board"]))
    window.title("D435i + P02  ·  静止采样")
    view = tk.Label(window)
    view.pack()
    title = tk.Label(window, text="等待画面")
    title.pack()
    tk.Label(
        window,
        text="空格  采一组拟合样本      P  试算      V  采一组验证样本      Q / Esc  正常结束",
    ).pack()
    status = tk.Label(
        window, text="姿态稳定后按键，提示保存完成前保持静止。", wraplength=620
    )
    status.pack(pady=6)
    request, running = None, True

    def close():
        nonlocal running
        running = False

    def key(event):
        nonlocal request
        k = event.keysym.lower()
        if k in ("q", "escape"):
            close()
        if request is None:
            request = {"space": "fit", "v": "holdout", "p": "check"}.get(k)

    window.bind("<KeyPress>", key)
    window.protocol("WM_DELETE_WINDOW", close)
    counts = {"fit": 0, "holdout": 0}
    rows = []
    while True:
        window.update()
        if not running:
            return len(rows)
        if request == "check":
            message = quick_check(meta, rows)
            print(message, flush=True)
            status.configure(text=message)
            request = None
        elif request:
            status.configure(text="正在保存静止窗口，请保持不动…")
            window.update_idletasks()
            try:
                row, rgb, z16, log = snapshot(pipe, detector, meta, link, baseline)
                pose = cal.rigid(row["T_B_E"])
                if cal.is_duplicate(pose, (np.asarray(r["T_B_E"]) for r in rows)):
                    raise ValueError("与已保存的位姿重复")
                row.update(
                    id=f"{len(rows) + 1:04d}", split=request, session=meta["session"]
                )
                store(root, row, rgb, z16, log)
                rows.append(row)
                counts[request] += 1
                message = (
                    f"已保存 {row['id']}  {request}    RMS {row['pnp_rms_px']:.3f} px"
                )
            except ValueError as exc:
                message = f"拒绝本次采样：{exc}"
                with (root / "rejected.jsonl").open("a", encoding="utf-8") as f:
                    f.write(
                        json.dumps(
                            {
                                "time_ns": time.time_ns(),
                                "split": request,
                                "reason": str(exc),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            request = None
            print(message, flush=True)
            status.configure(text=message)
        frames = pipe.wait_for_frames(2000)
        color = frames.get_color_frame()
        if not color:
            continue
        rgb = np.array(color.get_data(), copy=True)
        corners, ids, *_ = detector.detectBoard(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        n = 0 if ids is None else len(ids)
        if n:
            cv2.aruco.drawDetectedCornersCharuco(rgb, corners, ids, (20, 255, 110))
        title.configure(
            text=f"角点 {n}/24      拟合 {counts['fit']} / 20～30      独立验证 {counts['holdout']} / 5+"
        )
        view.image = ImageTk.PhotoImage(Image.fromarray(rgb), master=window)
        view.configure(image=view.image)


def run(args: argparse.Namespace) -> None:
    import tkinter as tk

    spec = json.loads(cal.BOARD_FILE.read_text())
    cal.make_board(spec)
    if args.out.exists():
        raise FileExistsError(f"请指定新目录，保留已有数据 {args.out}")
    before = read_link(args.interface)
    try:
        window = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("请从采集机桌面运行") from exc
    try:
        with camera(args.serial) as (pipe, camera_meta):
            cal.camera_model(camera_meta["color"])
            meta = dict(
                schema=cal.SCHEMA,
                session=uuid.uuid4().hex,
                arm="P02",
                interface=args.interface,
                board=spec,
                board_id=args.board_id,
                started_ns=time.time_ns(),
                **camera_meta,
            )
            args.out.mkdir(parents=True)
            cal.save_json(args.out / "session.json", meta)
            accepted = None
            try:
                accepted = interact(window, pipe, meta, args.out, read_link, before)
            finally:
                after = read_link(args.interface)
                tx_delta = check_link(before, after)
                cal.save_json(
                    args.out / "closed.json",
                    {
                        "session": meta["session"],
                        "complete": accepted is not None,
                        "accepted": accepted,
                        "tx_before": before["stats64"]["tx"],
                        "tx_after": after["stats64"]["tx"],
                        "tx_delta": tx_delta,
                        "closed_ns": time.time_ns(),
                    },
                )
            print(f"已结束，共 {accepted} 组，CAN TX 增量 0。目录 {args.out}")
    finally:
        window.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="仅监听已开启的 1 Mbit/s LISTEN-ONLY 接口。确认反馈来自 P02 后使用。"
    )
    parser.add_argument(
        "--interface", required=True, help="已处于硬件静默模式的 CAN 接口名"
    )
    parser.add_argument(
        "--out", required=True, type=Path, help="本批数据的新目录。重新夹板后另开一批"
    )
    parser.add_argument("--serial", help="有多台相机时指定 D435i 序列号")
    parser.add_argument("--board-id", default="charuco_a1", help="本批标定板编号")
    try:
        run(parser.parse_args())
    except KeyboardInterrupt:
        parser.exit(1, "采集中断。请用 Q 正常结束下一批。\n")
    except (
        ImportError,
        KeyError,
        OSError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
        cv2.error,
    ) as exc:
        parser.exit(1, f"采集终止：{exc}\n")
