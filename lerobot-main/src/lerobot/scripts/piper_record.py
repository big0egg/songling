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

import numpy as np

from lerobot.cameras.realsense.rgbd_stream import HostClock, Sampler, frameset
from lerobot.datasets.piper import DEFAULT_TASKS, RUNS_ROOT, PiperTask, load_task
from lerobot.datasets.piper.real_recorder import RawEpisode
from lerobot.processor.piper_geometry.calibration import Workspace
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

    def __init__(
        self,
        root: Path,
        interface: str,
        offset: int,
        *,
        single_arm: bool = False,
        stop_on_fault: bool = False,
    ):
        self.root, self.interface = root, interface
        self.single_arm = single_arm
        self.before = _link(interface, single_arm=single_arm)
        self.decoder = Decoder(offset, interface, stop_on_fault=stop_on_fault)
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


class Display:
    def __init__(self, window, scale: float):
        import tkinter as tk

        from calibration.preview import depth_palette

        self.window = window
        self.key = None
        self.paused = False
        self.palette = depth_palette(scale, 0.15, 1.2)
        self.palette[0] = 0
        window.title("PiPER   ·   RGB / Z16   ·   10 Hz")
        self.view = tk.Label(window, bg="#10202b")
        self.view.pack()
        self.status = tk.Label(window, pady=9, bg="#10202b", fg="#f6f7f8")
        self.status.pack(fill="x")
        tk.Label(
            window,
            text="空格  开始 / 停止     S  成功     F  失败     R  重录并保留上次     P  暂停预览     Q  退出",
            pady=8,
        ).pack()
        window.bind("<KeyPress>", lambda e: self.command(e.keysym.lower()))
        window.protocol("WM_DELETE_WINDOW", lambda: self.command("q"))
        self.last_refresh = 0

    def command(self, key: str) -> None:
        if key == "p":
            self.paused = not self.paused
        elif self.key not in ("q", "escape"):
            self.key = key

    def poll(self, cap, status: str):
        from PIL import Image, ImageTk

        if time.monotonic() - self.last_refresh > 0.09:
            if not self.paused:
                snap = cap.snapshot
                pair = np.hstack((snap.rgb, self.palette[snap.depth]))
                self.photo = ImageTk.PhotoImage(Image.fromarray(pair))
                self.view.configure(image=self.photo)
            self.status.configure(text=status + ("  ·  预览暂停" if self.paused else ""))
            self.last_refresh = time.monotonic()
        self.window.update()
        key, self.key = self.key, None
        return key


def run(
    pipe, view: Display, ws: Workspace, config: dict, base: Path, task: PiperTask, limit: int | None
) -> None:
    from tkinter import simpledialog

    mode = "仅诊断" if ws.profile["status"] == "diagnostic" else "正式"
    if ws.profile["status"] == "demonstration" and ws.profile["tcp"]["method"] == "nominal":
        mode = "示教（标称指尖）"
    mode = f"{task.task_id} · {task.name} · {mode}"
    while True:
        cap = frameset(pipe.wait_for_frames(2000), HostClock.now(), HostClock.now())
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
                    last = next(
                        (r for r in reversed(episode.rows[-10:]) if r["observation_error"] != "pending"), {}
                    )
                    goal = (
                        "无目标"
                        if bus.target_ns is None
                        else f"目标距今 {(received.mono_ns - bus.target_ns) / 1e6:.0f} ms"
                    )
                    status = (
                        f"{mode}录制  {len(episode.rows)}  ·  TX Δ0  ·  {goal}  ·  队列 {episode.queue.qsize()}  ·  "
                        f"同步 {last.get('sync_error_ms', 0):.1f} ms  ·  几何 {last.get('geometry_ms', 0):.1f} ms  {last.get('observation_error', '')}"
                    )
                    key = view.poll(cap, status)
                    if key in ("space", "q", "escape") or (limit and len(episode.rows) >= limit):
                        break
                # Close the final interval without waiting for any P01 instruction.
                deadline = episode.rows[-1]["planned_ns"] + 120_000_000
                time.sleep(max(0, (deadline - time.monotonic_ns()) / 1e9))
                bus.snapshot()
            episode.close()
            view.last_refresh = 0
            if key not in ("q", "escape"):
                key = None
            while key not in ("q", "escape", "s", "f", "r"):
                key = view.poll(cap, "录制已停止   ·   S 成功    F 失败    R 重录    Q 保留未确认片段并退出")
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
        with camera(ws.camera["serial"]) as (pipe, meta):
            if ws.camera != meta:
                raise ValueError("D435i or stream calibration changed")
            for _ in range(30):
                pipe.wait_for_frames(2000)
            run(pipe, Display(window, meta["depth_scale_m"]), ws, config, args.root, task, args.slots)
    finally:
        window.destroy()


if __name__ == "__main__":
    main()
