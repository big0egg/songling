"""V0.3 operator UI. Requires explicit --live and an already active hardware-silent CAN link."""

import argparse
import gzip
import json
import signal
import struct
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lerobot.cameras.realsense.rgbd_stream import (
    Capture,
    FrameSyncError,
    HostClock,
    Sampler,
    frameset,
    wait_for_fresh_rgbd,
)
from lerobot.datasets.piper import DEFAULT_TASKS, RUNS_ROOT, PiperTask, load_task
from lerobot.datasets.piper.real_recorder import RawEpisode, RecordingPreview
from lerobot.processor.piper_geometry.calibration import Workspace
from lerobot.processor.piper_geometry.preview import GREEN, RED, H, W, cloud_panel, label
from lerobot.robots.piper.stream import Decoder

from .piper_monitor import _link


class _Archive:
    """Tee every candump line, including unrecognized IDs. One monotonic receipt time per line."""

    def __init__(self, stream, log, arrivals):
        self.stream, self.log, self.arrivals = stream, log, arrivals

    def __iter__(self):
        for line in self.stream:
            self.arrivals.write(struct.pack("<q", time.monotonic_ns()))
            self.log.write(line)
            yield line

    def close(self) -> None:
        self.stream.close()


class PassiveLog:
    """Separate receive thread with bounded history. Never configure links or construct a driver."""

    def __init__(self, root: Path, interface: str, offset: int, *, single_arm: bool = False):
        self.root, self.interface = root, interface
        self.single_arm = single_arm
        self.before = _link(interface, single_arm=single_arm)
        self.decoder = Decoder(offset, interface)
        self.feedback = deque(maxlen=200)
        self.lock = threading.Lock()
        self.target_ns = None
        self.failure = None
        self.counters = None
        self.proc = None
        self.last_check = time.monotonic()

    def _receive(self) -> None:
        try:
            with (
                gzip.open(self.root / "can.log.gz", "xt", compresslevel=1, encoding="ascii") as log,
                (self.root / "can_arrival_ns.i64").open("xb") as receipts,
            ):
                archive = _Archive(self.proc.stdout, log, receipts)
                for e in self.decoder.read(archive):
                    if e.target:
                        if self.single_arm:
                            raise RuntimeError("unexpected P01 traffic on isolated P02 bus")
                        self.target_ns = e.ns if not e.reason else None
                    else:
                        with self.lock:
                            self.feedback.append(e)
        except Exception as exc:
            self.failure = exc

    def _check(self) -> dict:
        after = _link(self.interface, single_arm=self.single_arm)
        a, b = self.before["stats64"], after["stats64"]
        if (
            self.before["ifindex"] != after["ifindex"]
            or a["tx"] != b["tx"]
            or any(a["rx"][k] != b["rx"][k] for k in ("errors", "dropped"))
        ):
            raise RuntimeError("CAN interface, TX, drop or error counters changed")
        return {
            "tx_delta": 0,
            "rx_errors": 0,
            "rx_dropped": 0,
            "rx_delta": b["rx"]["packets"] - a["rx"]["packets"],
            "before": a,
            "after": b,
        }

    def snapshot(self) -> list:
        if self.failure or self.proc.poll() is not None or not self.thread.is_alive():
            raise RuntimeError("passive CAN capture stopped") from self.failure
        if time.monotonic() - self.last_check >= 1:
            self._check()
            self.last_check = time.monotonic()
        with self.lock:
            feedback = list(self.feedback)
        if not feedback or not -1_000_000 <= time.monotonic_ns() - feedback[-1].ns <= 200_000_000:
            raise RuntimeError("P02 feedback disconnected")
        return feedback

    def __enter__(self) -> "PassiveLog":
        self.proc = subprocess.Popen(
            ["stdbuf", "-oL", "candump", "-L", "-d", self.interface],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="ascii",
            start_new_session=True,
        )
        self.thread = threading.Thread(target=self._receive, name="piper-can", daemon=True)
        try:
            self.thread.start()
            limit = time.monotonic() + 3
            while len(self.feedback) < 12 and not self.failure and time.monotonic() < limit:
                time.sleep(0.01)
            self.snapshot()
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_) -> None:
        try:
            if self.proc.poll() is None:
                self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
                raise RuntimeError("candump stop timeout") from None
            self.thread.join(timeout=3)
            errors = self.proc.stderr.read()
            if (
                self.thread.is_alive()
                or self.failure
                or errors
                or self.proc.returncode not in (0, -signal.SIGINT, 128 + signal.SIGINT)
            ):
                raise RuntimeError(f"CAN receiver error {self.proc.returncode} {errors}") from self.failure
        finally:
            self.proc.stdout.close()
            self.proc.stderr.close()
            self.counters = self._check()
        if self.counters["rx_delta"] <= 0:
            raise RuntimeError("no CAN RX")


class RecordingRenderer:
    """Fixed four-panel view. All colour ranges are stable across frames."""

    HEADER = 28
    DISTANCE_M = 0.8

    def __init__(self, ws: Workspace):
        from calibration.preview import depth_palette

        self.center = (ws.geometry.lower + ws.geometry.upper) / 2
        self.span = ws.geometry.upper - ws.geometry.lower
        self.z_min = ws.geometry.lower[2]
        self.depth = depth_palette(ws.geometry.depth_scale, 0.15, 1.2)
        self.depth[0] = 0
        # Avoid dark endpoints that would hide low-lying points against the grid.
        height = np.linspace(48, 255, 256, dtype=np.uint8)
        distance = np.linspace(230, 30, 256, dtype=np.uint8)
        self.height = cv2.applyColorMap(height, cv2.COLORMAP_VIRIDIS)[:, 0, ::-1]
        self.distance = cv2.applyColorMap(distance, cv2.COLORMAP_TURBO)[:, 0, ::-1]
        # Separate headers keep the full RGB and depth fields visible.
        self.base = np.full((2 * (H + self.HEADER), 2 * W, 3), (12, 23, 34), dtype=np.uint8)
        for i, title in enumerate(
            ("RGB   /   D435i", "DEPTH   /   Z16", "XYZ   /   HEIGHT", "TCP   /   DISTANCE")
        ):
            x, y = i % 2 * W, i // 2 * (H + self.HEADER)
            self.base[y : y + self.HEADER, x : x + W] = (24, 41, 58)
            label(self.base, title, x + 12, y + 19)
        near, far = np.rint(np.array([0.15, 1.2]) / ws.geometry.depth_scale).astype(int)
        for x, y, palette, lo, hi in (
            (W, 0, self.depth[near : far + 1], 0.15, 1.2),
            (0, H + self.HEADER, self.height, self.z_min, ws.geometry.upper[2]),
            (W, H + self.HEADER, self.distance, 0, self.DISTANCE_M),
        ):
            self.base[y + 10 : y + 18, x + 298 : x + 392] = palette[
                np.linspace(0, len(palette) - 1, 94, dtype=int)
            ]
            label(self.base, f"{lo * 1000:.0f}", x + 260, y + 19, scale=0.44)
            label(self.base, f"{hi * 1000:.0f} mm", x + 400, y + 19, scale=0.44)

    def render(self, live: Capture, preview: RecordingPreview | None, yaw: float) -> np.ndarray:
        frame = self.base.copy()
        # After the first slot, never mix a newer camera exposure with an older cloud.
        capture = live if preview is None else preview.capture
        if capture is not None:
            snap = capture.snapshot
            top = frame[self.HEADER : self.HEADER + H]
            top[:, :W] = cv2.resize(snap.rgb, (W, H))
            top[:, W:] = self.depth[cv2.resize(snap.depth, (W, H), interpolation=cv2.INTER_NEAREST)]
        if preview is not None:
            label(frame, f"FRAME  {preview.row['frame_index']:06d}", W - 150, 19)
        if preview is None or preview.xyz is None or preview.vectors is None:
            message = "Waiting for recording" if preview is None else preview.row["observation_error"]
            for x in (0, W):
                label(frame, message[:48], x + 24, len(frame) - H // 2, GREEN if preview is None else RED)
            return frame

        tcp = np.asarray(preview.row["state"][12:15])
        height = (preview.xyz[:, 2] - self.z_min) / self.span[2]
        distance = preview.vectors[:, 3] / self.DISTANCE_M
        for i, (points, values, palette) in enumerate(
            (
                (preview.xyz, height, self.height),
                (tcp + preview.vectors[:, :3], distance, self.distance),
            )
        ):
            colors = palette[np.clip(values * 255, 0, 255).astype(np.uint8)]
            frame[-H:, i * W : (i + 1) * W] = cloud_panel(
                points, colors, self.center, tcp, yaw=yaw, vectors=i == 1, span=self.span
            )
        return frame


class _PreviewClosedError(Exception):
    """The operator quit while the camera was settling."""


class Display:
    def __init__(self, window, ws: Workspace):
        import tkinter as tk

        self.window = window
        self.key = None
        self.paused = False
        self.renderer = RecordingRenderer(ws)
        self.yaw = -0.55
        self.shown = None
        self.origin = "末端参考点" if ws.profile["status"] == "diagnostic" else "夹爪中心"
        window.title("PiPER   ·   RGB / Z16 / XYZ / TCP   ·   10 Hz")
        self.view = tk.Label(window, bg="#10202b", borderwidth=0)
        self.view.pack()
        self.quality = tk.Label(window, pady=4, bg="#10202b", fg="#40e89b")
        self.quality.pack(fill="x")
        self.status = tk.Label(window, pady=4, bg="#10202b", fg="#f6f7f8")
        self.status.pack(fill="x")
        tk.Label(
            window,
            text="空格  开始 / 停止     S  成功     F  失败     R  保留并重录     ← →  旋转点云     P  暂停预览     Q  退出",
            pady=8,
        ).pack()
        window.bind("<KeyPress>", lambda e: self.command(e.keysym.lower()))
        window.protocol("WM_DELETE_WINDOW", lambda: self.command("q"))
        self.last_refresh = 0

    def command(self, key: str) -> None:
        if key == "p":
            self.paused = not self.paused
            self.last_refresh = 0
        elif key in ("left", "right"):
            self.yaw += -0.15 if key == "left" else 0.15
            self.last_refresh = 0
        elif self.key not in ("q", "escape"):
            self.key = key

    def waiting(self, message: str) -> None:
        from PIL import Image, ImageTk

        self.photo = ImageTk.PhotoImage(Image.fromarray(self.renderer.base))
        self.view.configure(image=self.photo)
        self.quality.configure(text=message, fg="#ffce49")
        self.status.configure(text="等待 D435i 时间戳稳定   ·   就绪后按空格开始   ·   Q 退出")
        self.shown = None
        self.last_refresh = 0
        self.process_wait_events()

    def process_wait_events(self) -> None:
        self.window.update()
        if self.key in ("q", "escape"):
            raise _PreviewClosedError
        # Do not queue a start request while the display has no usable frame.
        self.key = None
        self.paused = False

    def poll(self, cap: Capture, status: str, episode: RawEpisode | None = None):
        from PIL import Image, ImageTk

        preview = episode.latest_preview if episode is not None else None
        changed = preview is not self.shown
        if time.monotonic() - self.last_refresh > 0.09 or (changed and not self.paused):
            if not self.paused and (preview is None or changed or not self.last_refresh):
                frame = self.renderer.render(cap, preview, self.yaw)
                self.photo = ImageTk.PhotoImage(Image.fromarray(frame))
                self.view.configure(image=self.photo)
                self.shown = preview
                if preview is None:
                    self.quality.configure(
                        text=f"开始录制后显示同帧点云和矢量距离，绿点为{self.origin}", fg="#a7b8c9"
                    )
                elif preview.xyz is None:
                    self.quality.configure(
                        text=f"本帧无有效点云  ·  {preview.row['observation_error']}", fg="#ff605a"
                    )
                else:
                    row = preview.row
                    self.quality.configure(
                        text=(
                            f"裁剪 {row['crop_points']}   →   体素 {row['voxel_points']}   →   FPS {len(preview.xyz)} 点"
                            f"     ·     同步 {row['sync_error_ms']:.1f} ms     ·     几何 {row['geometry_ms']:.1f} ms"
                        ),
                        fg="#40e89b",
                    )
            if episode is not None:
                status += f"  ·  无效观测 {episode.invalid_observations}"
            self.status.configure(text=status + ("  ·  预览暂停" if self.paused else ""))
            self.last_refresh = time.monotonic()
        self.window.update()
        key, self.key = self.key, None
        return key


def _preview_frame(pipe: Any, view: Display) -> Capture:
    clock = HostClock.now()
    frames = pipe.wait_for_frames(2000)
    received = HostClock.now()
    try:
        return frameset(frames, clock, received, check_rgb_age=True)
    except FrameSyncError as exc:
        print(f"D435i 预览丢弃异常帧，重新同步  ·  {exc}", flush=True)
    view.waiting("预览时间戳异常，等待连续 3 对有效帧")
    _, count, capture = wait_for_fresh_rgbd(pipe, recovery=True, on_wait=view.process_wait_events)
    print(f"D435i 预览已恢复  ·  共检查 {count} 对帧", flush=True)
    return capture


def run(
    pipe, view: Display, ws: Workspace, config: dict, base: Path, task: PiperTask, limit: int | None
) -> None:
    from tkinter import simpledialog

    mode = "仅诊断" if ws.profile["status"] == "diagnostic" else "正式"
    if ws.profile["status"] == "demonstration" and ws.profile["tcp"]["method"] == "nominal":
        mode = "示教（标称指尖）"
    mode = f"{task.task_id} · {task.name} · {mode}"
    while True:
        cap = _preview_frame(pipe, view)
        key = view.poll(cap, f"{mode}预览   ·   Space 开始录制")
        if key in ("q", "escape"):
            return
        if key != "space":
            continue
        clock = HostClock.now()
        episode = RawEpisode.start(base, ws, config, clock.offset, task)
        sampler = Sampler()
        try:
            with PassiveLog(episode.root, config["interface"], clock.offset) as bus:
                while True:
                    frames = pipe.wait_for_frames(1000)
                    received = HostClock.now()
                    cap = frameset(frames, clock, received)
                    feedback = bus.snapshot()
                    for planned, item in sampler.push(cap):
                        episode.submit(planned, item, feedback)
                        if limit and len(episode.rows) >= limit:
                            break
                    goal = (
                        "无目标"
                        if bus.target_ns is None
                        else f"目标距今 {(received.mono_ns - bus.target_ns) / 1e6:.0f} ms"
                    )
                    status = f"{mode}录制  {len(episode.rows)}  ·  TX Δ0  ·  {goal}  ·  队列 {episode.queue.qsize()}"
                    key = view.poll(cap, status, episode)
                    if key in ("space", "q", "escape") or (limit and len(episode.rows) >= limit):
                        break
                # Close the final interval without waiting for any P01 instruction.
                deadline = episode.rows[-1]["planned_ns"] + 120_000_000
                time.sleep(max(0, (deadline - time.monotonic_ns()) / 1e9))
                bus.snapshot()
            episode.close()
            view.paused = False
            view.last_refresh = 0
            if key not in ("q", "escape"):
                key = None
            while key not in ("q", "escape", "s", "f", "r"):
                key = view.poll(
                    cap, "录制已停止   ·   S 成功    F 失败    R 重录    Q 保留未确认片段并退出", episode
                )
                time.sleep(0.02)
            outcome = {"s": "success", "f": "failed", "r": "retry"}.get(key, "interrupted")
            note = ""
            if outcome == "failed":
                note = simpledialog.askstring("失败记录", "失败原因或人工干预情况", parent=view.window) or ""
            report = episode.finish(outcome, bus.counters, note)
            print(episode.root, outcome, json.dumps(report, ensure_ascii=False), flush=True)
        except BaseException as exc:
            episode.abort(repr(exc))
            raise
        if outcome == "interrupted":
            return
        if outcome == "retry":
            view.command("space")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--live", action="store_true", required=True, help="explicit hardware preview and passive capture"
    )
    p.add_argument("--task_id", type=int, required=True, help="project task ID from configs/tasks.yaml")
    p.add_argument(
        "--workspace", type=Path, help="override the default demonstration or diagnostic workspace"
    )
    p.add_argument(
        "--diagnostic", action="store_true", help="explicit non-training capture with diagnostic calibration"
    )
    p.add_argument("--config", type=Path, default=DEFAULT_TASKS)
    p.add_argument("--root", type=Path, default=RUNS_ROOT, help="parent directory of task folders")
    p.add_argument("--slots", type=int, help="stop automatically after this many planned slots")
    args = p.parse_args()
    if args.slots is not None and args.slots < 1:
        p.error("--slots must be positive")
    try:
        task, config = load_task(args.task_id, args.config)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    workspace = args.workspace or RUNS_ROOT / "v03" / (
        "diagnostic_2048.json" if args.diagnostic else "workspace.json"
    )
    ws = Workspace(json.loads(workspace.read_text()))
    if args.diagnostic:
        if ws.profile["status"] != "diagnostic":
            p.error("diagnostic mode requires a diagnostic workspace")
    else:
        ws.require_real()
    print(f"task_id={task.task_id} {task.name} | {task.description} | workspace={workspace}", flush=True)
    import tkinter as tk

    from calibration.d435i import camera

    _link(config["interface"])
    window = tk.Tk()
    try:
        view = Display(window, ws)
        view.waiting("相机预热中，等待连续 30 对有效帧")
        with camera(ws.camera["serial"]) as (pipe, meta):
            if ws.camera != meta:
                raise ValueError("D435i or stream calibration changed")
            count = wait_for_fresh_rgbd(pipe, on_wait=view.process_wait_events)[1]
            print(f"D435i 预热完成  ·  共检查 {count} 对帧", flush=True)
            run(pipe, view, ws, config, args.root, task, args.slots)
    except _PreviewClosedError:
        return
    finally:
        window.destroy()


if __name__ == "__main__":
    main()
