"""D435i 双路取景。仅预览，不保存图像或读取 CAN。"""

import argparse
import json
import time

import cv2
import numpy as np

if __package__:
    from . import solve as cal
    from .d435i import FPS, HEIGHT, WIDTH, camera
else:
    import solve as cal
    from d435i import FPS, HEIGHT, WIDTH, camera


def depth_palette(scale: float, near: float, far: float) -> np.ndarray:
    """Map Z16 counts to fixed RGB colours. Only zero means missing depth."""
    metres = np.arange(65536, dtype=np.float64) * scale
    levels = np.clip((far - metres) / (far - near), 0, 1)
    # Avoid the dark ends of TURBO so distant objects stay distinct from holes.
    bgr = cv2.applyColorMap(
        np.rint(32 + levels * 198).astype(np.uint8), cv2.COLORMAP_TURBO
    )
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).reshape(-1, 3)


def render_pair(
    rgb: np.ndarray,
    depth: np.ndarray,
    palette: np.ndarray,
    depth_only: bool = False,
    detector: cv2.aruco.CharucoDetector | None = None,
) -> tuple[np.ndarray, int]:
    """Use depth aligned to the colour frame for display only."""
    right = palette[depth]
    if not depth_only:
        right = cv2.addWeighted(rgb, 0.38, right, 0.62, 0)
    right[depth == 0] = 0
    pair = np.hstack((rgb, right))
    count = 0
    if detector is not None:
        corners, *_ = detector.detectBoard(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if corners is not None:
            count = len(corners)
            for x, y in np.rint(corners.reshape(-1, 2)).astype(int):
                cv2.circle(pair, (x, y), 4, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.circle(pair, (x, y), 3, (52, 255, 166), 2, cv2.LINE_AA)
    return pair, count


def preview(args: argparse.Namespace) -> None:
    import tkinter as tk

    import pyrealsense2 as rs
    from PIL import Image, ImageOps, ImageTk

    # The project's opencv-python-headless build has no imshow backend.
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError("无法打开窗口，请从采集笔记本的图形桌面终端运行。") from exc

    try:
        root.title("D435i  ·  RGB / RGB-D 双路取景")
        root.configure(bg="#101820")
        root.columnconfigure((0, 1), weight=1, uniform="panel")
        root.rowconfigure(1, weight=1)
        width = min(2 * WIDTH, int(root.winfo_screenwidth() * 0.94))
        root.geometry(f"{width}x{round(width * HEIGHT / (2 * WIDTH)) + 84}")
        style = {
            "bg": "#101820",
            "fg": "#e5f2f6",
            "font": ("Noto Sans CJK SC", 11),
            "pady": 7,
        }
        left_title = tk.Label(root, text="RGB  ·  等待相机", **style)
        right_title = tk.Label(root, text="RGB-D  ·  等待深度", **style)
        left_title.grid(row=0, column=0)
        right_title.grid(row=0, column=1)
        view = tk.Label(root, bg="#080d12", bd=0, highlightthickness=0)
        view.grid(row=1, column=0, columnspan=2, sticky="nsew")
        keys = "C 标定板角点     D 叠加 / 纯深度     Q 或 Esc 退出"
        tk.Label(root, text=keys, **style).grid(row=2, column=0)
        legend = f"近 {args.near:g} m（红） → 远 {args.far:g} m（蓝）    黑色为无深度"
        tk.Label(root, text=legend, **style).grid(row=2, column=1)

        running = True
        depth_only = False
        show_board = args.charuco

        def close() -> None:
            nonlocal running
            running = False

        def keypress(event) -> None:
            nonlocal depth_only, show_board
            key = event.keysym.lower()
            if key in ("escape", "q"):
                close()
            elif key == "d":
                depth_only = not depth_only
            elif key == "c":
                show_board = not show_board

        root.protocol("WM_DELETE_WINDOW", close)
        root.bind("<KeyPress>", keypress)
        root.update()
        if not running:
            return

        board = cal.make_board(json.loads(cal.BOARD_FILE.read_text()))
        detector = cv2.aruco.CharucoDetector(board)
        total = len(board.getChessboardCorners())
        with camera(args.serial) as (pipe, meta):
            align = rs.align(rs.stream.color)
            palette = depth_palette(meta["depth_scale_m"], args.near, args.far)
            last_pair = start = time.monotonic()
            count, hz = 0, 0.0
            print(f"D435i  {WIDTH}×{HEIGHT} @ {FPS} Hz    {keys}")
            while True:
                root.update()
                if not running:
                    break
                frames = pipe.poll_for_frames()
                if (
                    not frames
                    or not frames.get_color_frame()
                    or not frames.get_depth_frame()
                ):
                    if time.monotonic() - last_pair > 5:
                        raise RuntimeError(
                            "连续 5 秒未收到完整 RGB-D 帧，请检查相机连接。"
                        )
                    time.sleep(0.004)
                    continue
                aligned = align.process(frames)
                color, z16 = aligned.get_color_frame(), aligned.get_depth_frame()
                if not color or not z16:
                    raise RuntimeError("深度对齐失败，未得到完整的彩色和深度图。")
                rgb = np.asanyarray(color.get_data())
                depth = np.asanyarray(z16.get_data())
                pair, corners = render_pair(
                    rgb, depth, palette, depth_only, detector if show_board else None
                )

                last_pair = time.monotonic()
                count += 1
                if last_pair - start >= 0.5:
                    hz = count / (last_pair - start)
                    count, start = 0, last_pair
                board_info = (
                    f"    ChArUco  {corners}/{total} 角点" if show_board else ""
                )
                left_title.configure(
                    text=f"RGB    {WIDTH} × {HEIGHT}    {hz:.1f} FPS{board_info}"
                )
                mode = "纯深度" if depth_only else "RGB-D 叠加"
                coverage = 100 * np.count_nonzero(depth) / depth.size
                right_title.configure(
                    text=f"{mode}    对齐至 RGB    有效深度 {coverage:.1f}%"
                )
                image = Image.fromarray(pair)
                size = (max(8, view.winfo_width()), max(3, view.winfo_height()))
                if size != image.size:
                    image = ImageOps.contain(image, size, Image.Resampling.BILINEAR)
                photo = ImageTk.PhotoImage(image, master=root)
                view.configure(image=photo)
                view.image = photo  # Tk keeps only the image name.
    finally:
        root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", help="多台 D435i 时指定设备序列号")
    parser.add_argument(
        "--near", type=float, default=0.2, help="色带近端，单位 m，默认 0.2"
    )
    parser.add_argument(
        "--far", type=float, default=1.5, help="色带远端，单位 m，默认 1.5"
    )
    parser.add_argument("--charuco", action="store_true", help="启动时显示标定板角点")
    options = parser.parse_args()
    if not 0 <= options.near < options.far < float("inf"):
        parser.error("显示范围应满足 0 ≤ near < far，单位为米。")
    try:
        preview(options)
    except KeyboardInterrupt:
        pass
    except (ImportError, OSError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"预览失败：{error}\n")
