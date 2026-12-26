"""Four-panel shadow preview. Only display values are projected into screen coordinates."""

import threading
import time
from collections import deque
from collections.abc import Callable

import cv2
import numpy as np

INK = (218, 230, 241)
GREEN = (64, 232, 155)
RED = (255, 96, 90)
BLUE = (66, 157, 255)
YELLOW = (255, 206, 73)
W, H = 480, 360
KEY_COMMANDS = {"space": "/start", "r": "/reset", "q": "/stop", "escape": "/stop", "h": "/help"}
LIVE_KEYS = KEY_COMMANDS | {"space": "/space", "p": "/toggle", "s": "/success", "f": "/failure"}
LIVE_STATES = {
    "startup": ("启动回位", "HOMING", BLUE),
    "ready": ("等待开始", "READY", "#a7b8c9"),
    "running": ("推理执行", "RUNNING", GREEN),
    "pausing": ("正在暂停", "STOPPING", "#ff9846"),
    "paused": ("已暂停", "PAUSED", YELLOW),
    "ending": ("正在结束", "ENDING", "#ff9846"),
    "review": ("标记结果", "S / F", "#d5a0ff"),
    "review_settling": ("复核停稳", "RECHECK", YELLOW),
    "homing": ("正在回位", "HOMING", BLUE),
    "stopping_home": ("中断回位", "STOPPING", "#ff9846"),
    "home_paused": ("回位暂停", "R: HOME", YELLOW),
    "home_settling": ("等待停稳", "SETTLING", YELLOW),
    "home_required": ("需要回位", "R: HOME", YELLOW),
    "saving": ("保存结果", "SAVING", BLUE),
    "locked": ("动作锁定", "LOCKED", RED),
    "fault": ("故障锁定", "FAULT", RED),
    "exit": ("退出中", "EXIT", YELLOW),
}


def label(image, text, x, y, color=INK, scale=0.49):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _cloud(xyz, colors, center, current, past, future, yaw, status, vectors):
    panel = np.full((H, W, 3), (12, 23, 34), dtype=np.uint8)
    c, s = np.cos(yaw), np.sin(yaw)
    projection = np.array([[c, -s, 0], [s * 0.58, c * 0.58, -0.815]])

    def project(p):
        return np.rint((np.asarray(p) - center) @ projection.T * 470 + [W / 2, H / 2]).astype(np.int32)

    for delta in np.arange(-0.3, 0.31, 0.1):
        for ax in (0, 1):
            grid = np.array([[-0.3, delta, -0.16], [0.3, delta, -0.16]])
            grid[:, :2] = grid[:, [ax, 1 - ax]]
            cv2.polylines(panel, [project(center + grid)], False, (33, 51, 65))
    pts = project(xyz)
    src = tuple(project(current))
    if vectors:
        for pt in pts[::48]:
            cv2.arrowedLine(panel, src, tuple(pt), (54, 84, 106), 1, cv2.LINE_AA, tipLength=0.05)
    x, y = pts.T
    mask = (x > 0) & (y > 0) & (x < W - 1) & (y < H - 1)
    for dx, dy in ((0, 0), (0, 1), (1, 0), (-1, 0), (0, -1)):
        panel[y[mask] + dy, x[mask] + dx] = colors[mask]
    if len(past) > 1:
        cv2.polylines(panel, [project(past)], False, YELLOW, 2, cv2.LINE_AA)
    if future is not None and status != "priming":
        path = project(np.vstack([current, future]))
        color = RED if status in ("expired", "ik_failed") else BLUE
        cv2.polylines(panel, [path], False, color, 2, cv2.LINE_AA)
        for pt in path[1:]:
            cv2.circle(panel, tuple(pt), 4, color, -1, cv2.LINE_AA)
    cv2.circle(panel, src, 6, GREEN, -1, cv2.LINE_AA)
    return panel


def render(sample, tcp, history, center, yaw, hz, scale, gpu, execution=False, *, locked=False):
    rgb = sample.capture.snapshot.rgb
    depth = sample.capture.snapshot.depth
    z = depth.astype(np.float32) * scale
    depth_color = cv2.applyColorMap(np.clip((1.5 - z) * 200, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    depth_color[depth == 0] = 0
    frame = np.full((2 * H + 76, W * 2, 3), (8, 17, 28), dtype=np.uint8)
    frame[:H, :W] = cv2.resize(rgb, (W, H))
    frame[:H, W:] = cv2.resize(depth_color[..., ::-1], (W, H))
    m = sample.metrics
    for i, values in enumerate((sample.xyz[:, 2] * 620 + 24, sample.vectors[:, 3] * 330)):
        colors = cv2.applyColorMap(np.clip(values, 0, 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[:, 0, ::-1]
        frame[H : 2 * H, i * W : (i + 1) * W] = _cloud(
            sample.xyz, colors, center, sample.state[12:15], history, tcp, yaw, m.get("status"), i == 1
        )
    for x, y, title in (
        (0, 0, "RGB   /   D435i"),
        (W, 0, "DEPTH   /   Z16"),
        (0, H, "XYZ   /   height"),
        (W, H, "TCP VECTORS   /   distance"),
    ):
        cv2.rectangle(frame, (x, y), (x + W - 1, y + 27), (15, 29, 43), -1)
        label(frame, title, x + 12, y + 19)
    if locked:
        label(frame, "P02   /   MOTION LOCKED", 12, 2 * H + 23, RED)
        label(frame, "Monitor only    /    Q to quit", 12, 2 * H + 53, YELLOW)
        return frame
    label(
        frame,
        "P02   /   LIVE CONTROL" if execution else "SHADOW   /   TX disabled",
        12,
        2 * H + 23,
        RED if execution else GREEN,
    )
    for i, (txt, color) in enumerate(
        [("TCP", GREEN), ("History", YELLOW), ("Predicted", BLUE), ("Expired", RED)]
    ):
        label(frame, txt, 280 + 103 * i, 2 * H + 23, color)
    label(frame, "Arrows: rotate   Q: quit", 724, 2 * H + 23)
    if tcp is None:
        message = {
            "priming": "Waiting for a fresh observation",
            "waiting": "RTC    Waiting for a fresh prediction",
            "starved": "RTC    Queue exhausted, restarting",
            "expired_chunk": "RTC    Expired prediction, restarting",
        }.get(
            m.get("status"),
            "Live feedback    /    H for shortcuts"
            if execution
            else "Ready    SPACE to start    /    H for help",
        )
        label(frame, message, 12, 2 * H + 53, GREEN)
        return frame
    network = "queued" if m["network_ms"] is None else f"{m['network_ms']:.1f} ms"
    label(
        frame,
        f"{m['inference_mode'].upper()}  {hz:.1f} Hz   Step {m['action_index'] + 1}/{len(m['actions'])}"
        f"   Queue {m['queue_remaining']}   Delay {m.get('inference_delay', '-')}   XYZ {m['geometry_ms']:.1f} ms"
        f"   Net {network}   Slot {m['total_ms']:.1f} ms   {m['status'].upper()}",
        12,
        2 * H + 46,
        RED if m["status"] in ("expired", "ik_failed") else INK,
    )
    if "ik_ms" in m:
        info = f"E10   Placo {m['ik_ms']:.2f} ms"
        if "ik_mm" in m:
            info += f"   TCP error {m['ik_mm']:.2f} mm / {m['ik_deg']:.2f} deg"
        if m.get("dispatch_error"):
            info += f"   {m['dispatch_error']}"
        label(frame, info[:112], 12, 2 * H + 68, RED if m.get("dispatch_error") else INK, scale=0.45)
        return frame
    summary = m["recent_refill_ms"]
    timing = "/".join(f"{summary[k]:.1f}" for k in ("p50", "p95", "p99")) if summary else "-"
    label(
        frame,
        f"Refill {m['prediction_hz']:.1f} Hz   P50/95/99 {timing} ms    Expired {m['expired_slots']}"
        f"   Empty {m['queue_exhaustions']}   {gpu} {m['vram_mib']:.0f} MiB",
        12,
        2 * H + 68,
        INK,
        scale=0.45,
    )
    return frame


def _shortcut_panels(execution=False):
    """Draw once with FreeType. Some Linux Tk builds only have bitmap fonts."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.truetype("NotoSansCJK-Regular.ttc", 15, index=2)
        chinese = True
    except OSError:
        font = ImageFont.load_default(size=15)
        chinese = False
    keys = ("Space", "R", "H", "Left / Right", "Q / Esc")
    names = (
        ("开始", "重置", "帮助", "旋转", "退出") if chinese else ("Start", "Reset", "Help", "Rotate", "Exit")
    )
    if execution:
        keys = ("Space", "P", "R", "S/F", "H", "Q/Esc")
        names = (
            ("开始/结束", "暂停/继续", "回位", "成功/失败", "帮助", "退出")
            if chinese
            else ("Start/end", "Pause/resume", "Home", "Result", "Help", "Exit")
        )
    bars = {}
    for active in LIVE_STATES if execution else (False, True):
        bar = Image.new("RGB", (2 * W, 46), "#101e2c")
        draw = ImageDraw.Draw(bar)
        color = BLUE if active else GREEN
        states = ("等待开始", "推理中") if chinese else ("Ready", "Running")
        if execution:
            zh, en, color = LIVE_STATES[active]
            text = zh if chinese else en
        else:
            text = states[active]
        draw.ellipse((16, 19, 24, 27), fill=color)
        draw.text((33, 22), text, color, font, anchor="lm")
        if active == "ending":
            notice = (
                "等待最后一个目标到位并停稳。此时按 R 无效。    P 请求暂停    Q / Esc 退出"
                if chinese
                else "Waiting for the last target to settle. R disabled.    P pause    Q / Esc quit"
            )
            draw.text((130, 22), notice, YELLOW, font, anchor="lm")
            bars[active, True] = bars[active, False] = bar
            continue
        if active == "review_settling":
            notice = (
                "到位标志变化，正在重新确认停稳。恢复后请重新按键，操作不会排队。    Q / Esc 退出"
                if chinese
                else "Rechecking arrival. No keys queued. Press again when ready.    Q / Esc quit"
            )
            draw.text((130, 22), notice, YELLOW, font, anchor="lm")
            bars[active, True] = bars[active, False] = bar
            continue
        if active == "review":
            notice = (
                "S 成功    F 失败    R 跳过标记并回位（计为中止）    Q / Esc 退出"
                if chinese
                else "S success    F failure    R skip label and home (aborted)    Q / Esc quit"
            )
            draw.text((130, 22), notice, INK, font, anchor="lm")
            bars[active, True] = bars[active, False] = bar
            continue
        if active == "home_settling":
            notice = (
                "正在确认连续停稳 200 ms，恢复就绪后请重新按空格。无需按 R。    Q / Esc 退出"
                if chinese
                else "Waiting for 200 ms of stability. Press Space again when ready. No R needed.    Q / Esc quit"
            )
            draw.text((130, 22), notice, YELLOW, font, anchor="lm")
            bars[active, True] = bars[active, False] = bar
            continue
        if active in ("home_paused", "home_required"):
            notice = (
                "确认现场后按 R 重新回位。空格和 P 不会启动运动。    Q / Esc 退出"
                if chinese
                else "Check the area. Press R to home again. Space and P disabled.    Q / Esc quit"
            )
            draw.text((130, 22), notice, YELLOW, font, anchor="lm")
            bars[active, True] = bars[active, False] = bar
            continue
        if active in ("startup", "homing"):
            notice = (
                "先回位六轴，再调整夹爪。停稳后请重新按空格开始。    P 暂停    Q / Esc 退出"
                if chinese
                else "Homing joints, then gripper. Press Space only once ready.    P pause    Q / Esc quit"
            )
            draw.text((130, 22), notice, YELLOW, font, anchor="lm")
            bars[active, True] = bars[active, False] = bar
            continue
        if active == "locked":
            notice = (
                "仅监控，未确认可恢复。禁止启动、继续和回位。   Q / Esc 退出"
                if chinese
                else "Monitor only. Start, resume and home disabled.    Q / Esc to quit"
            )
            draw.text((130, 22), notice, YELLOW, font, anchor="lm")
            bars[active, True] = bars[active, False] = bar
            continue
        x = 130
        for key, name in zip(keys, names, strict=True):
            width = int(draw.textlength(key, font)) + 18
            draw.rounded_rectangle((x, 10, x + width, 36), radius=5, fill="#263e55")
            draw.text((x + width // 2, 22), key, "#f4f8fc", font, anchor="mm")
            x += width + 8
            draw.text((x, 22), name, INK, font, anchor="lm")
            x += int(draw.textlength(name, font)) + (16 if execution else 28)
        bars[active, True] = bar.copy()
        hint = "单击画面激活按键" if chinese else "Click to focus"
        draw.text((2 * W - 16, 22), hint, YELLOW, font, anchor="rm")
        bars[active, False] = bar

    panel = Image.new("RGB", (500, 232), "#101e2c")
    draw = ImageDraw.Draw(panel)
    draw.rectangle((0, 0, 499, 231), outline="#42607b")
    title = "快捷键    /    只预测，不下发动作" if chinese else "Keyboard controls    /    TX disabled"
    if execution:
        title = "真机控制    /    空格可使机械臂运动" if chinese else "Live P02    /    Space permits motion"
    draw.text((24, 24), title, RED if execution else GREEN, font, anchor="lm")
    entries = [
        ("Space", "开始新一轮预测" if chinese else "Start a fresh run", "/start"),
        ("R", "清空预测，返回等待，不回位" if chinese else "Clear predictions and wait", "/reset"),
        ("Q / Esc", "保存日志并退出" if chinese else "Save logs and quit", "/stop"),
        ("Left / Right", "旋转点云视角" if chinese else "Rotate point clouds", ""),
        ("H", "收起帮助，推理不暂停" if chinese else "Hide help, keep running", "/help"),
    ]
    if execution:
        entries = [
            ("Space", "开始或正常结束本轮" if chinese else "Start / finish trial", "/start /end"),
            ("P", "暂停或重新推理" if chinese else "Pause / resume", "/pause /resume"),
            ("R", "关节和夹爪回位" if chinese else "Home joints + gripper", "/reset"),
            ("S / F", "标记成功或失败" if chinese else "Mark trial", "/success /failure"),
            ("Q / Esc", "停止并退出" if chinese else "Stop and exit", "/stop"),
        ]
    for y, (key, text, command) in enumerate(entries, 1):
        draw.text((24, 32 + y * 34), key, YELLOW, font, anchor="lm")
        draw.text((146, 32 + y * 34), text, INK, font, anchor="lm")
        draw.text((476, 32 + y * 34), command, "#a5bed3", font, anchor="rm")
    return bars, panel


class ShadowPreview:
    def __init__(self, shutdown, geometry, *, execution=False, home_on_start: bool = False):
        import tkinter as tk

        import torch

        self.window = tk.Tk()
        self.execution = execution
        self._initial_phase = "startup" if home_on_start else "ready"
        self._owner = threading.get_ident()
        self._updates = deque(maxlen=1)
        self._last_status = None
        self._last_live = None
        self.window.title(
            "PiPER    |    FlowDP3    /    " + ("P02 LIVE CONTROL" if execution else "Live shadow")
        )
        self._shutdown = shutdown
        self._dispatch: Callable[[str], None] | None = None
        self._held: dict[str, str | None] = {}
        self.window.protocol("WM_DELETE_WINDOW", self._stop)
        self.window.bind("<Button-1>", lambda _: self.window.focus_set())
        self.window.bind("<KeyPress>", self._press)
        self.window.bind("<KeyRelease>", self._release)
        self.window.bind("<FocusOut>", lambda _: self._focus(False))
        self.window.bind("<FocusIn>", lambda _: self._focus(True))
        self.window.bind("<Left>", lambda _: self.rotate(-0.15))
        self.window.bind("<Right>", lambda _: self.rotate(0.15))
        self.image = tk.Label(self.window, borderwidth=0)
        self.image.pack()
        self.history = deque(maxlen=50)
        self.center = (geometry.lower + geometry.upper) / 2
        self.scale = geometry.depth_scale
        self.gpu = torch.cuda.get_device_name().replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
        self.yaw = -0.55

    def bind_commands(self, dispatch: Callable[[str], None]) -> None:
        """Attach local shortcuts only when LeRobot has started an interactive session."""
        import tkinter as tk

        from PIL import ImageTk

        self._dispatch = dispatch
        bars, panel = _shortcut_panels(self.execution)
        self._bars = {state: ImageTk.PhotoImage(image) for state, image in bars.items()}
        self._bar_state = (self._initial_phase if self.execution else False, False)
        self._bar = tk.Label(self.window, image=self._bars[self._bar_state], borderwidth=0)
        self._bar.pack(before=self.image)
        self._help_image = ImageTk.PhotoImage(panel)
        self._help = tk.Label(self.image, image=self._help_image, borderwidth=0)
        if self.execution:
            self._status = tk.Label(self.window, anchor="w", bg="#101e2c", fg="#dae6f1", padx=14, pady=5)
            self._status.pack(fill="x")
            # An unmapped window has no focus yet. A real FocusOut always revokes motion.
            if self.window.focus_get() is not None:
                self._focus(True)

    def _focus(self, active: bool) -> None:
        if not active:
            # Do not let a key held across a focus switch restart an arm on autorepeat.
            held = [key for key, job in self._held.items() if job is None and key in ("space", "p", "r")]
            self._clear_keys()
            if self.execution:
                self._held.update(dict.fromkeys(held))
        if self.execution and self._dispatch is not None:
            self._dispatch("/focus" if active else "/blur")

    def _stop(self) -> None:
        if self._dispatch is None:
            self._shutdown.set()
        else:
            self._dispatch("/stop")

    def _press(self, event) -> None:
        key = event.keysym.lower()
        commands = LIVE_KEYS if self.execution else KEY_COMMANDS
        if key not in commands or event.state & (0x04 | 0x08 | 0x40):  # Ctrl, Alt, Super
            return
        if key in self._held:
            pending = self._held[key]
            if pending is not None:
                self.window.after_cancel(pending)
                self._held[key] = None
            return
        self._held[key] = None
        command = commands[key]
        if command == "/stop":
            self._stop()
        elif self._dispatch is not None:
            if command == "/help":
                if self.execution and self._bar_state[0] == "locked":
                    return
                if self._help.winfo_manager():
                    self._help.place_forget()
                    return
                self._help.place(relx=0.5, rely=0.5, anchor="center")
            self._dispatch(command)

    def _release(self, event) -> None:
        # On X11 auto-repeat generates a release and another press in the same event batch.
        key = event.keysym.lower()
        if key in self._held and self._held[key] is None:
            self._held[key] = self.window.after_idle(self._held.pop, key, None)

    def _clear_keys(self) -> None:
        for job in self._held.values():
            if job is not None:
                self.window.after_cancel(job)
        self._held.clear()

    def poll(self) -> None:
        if threading.get_ident() == self._owner:
            self.window.update()

    def refresh(self, session) -> None:
        """Service Tk even when camera reads, drive confirmation or RTC block the worker."""
        self.poll()
        state = (session.phase, session.focused)
        if state != self._bar_state:
            self.history.clear()
            if session.phase == "locked":
                self._updates.clear()
                self._last_live = None
                self._help.place_forget()
            self._bar.configure(image=self._bars[state])
            self._bar_state = state
        rec = session.recorder
        scores = session.results
        seconds = int(time.monotonic() - session.started) if session.episode else 0
        total = scores["success"] + scores["failure"]
        ratio = f"{scores['success'] / total:.0%}" if total else "--"
        archive = (
            "Save off"
            if rec is None
            else (
                f"{rec.name}  {rec.count} frames  Queue {rec.capacity - len(rec.free)}/{rec.capacity}  Dropped {rec.dropped}"
            )
        )
        text = session.message or (
            f"{archive}   {seconds}s    S {scores['success']}   F {scores['failure']}   "
            f"Aborted {scores['aborted']}   Success {ratio}     P is not an emergency stop"
        )
        if text != self._last_status:
            self._status.configure(
                text=text,
                fg="#ffba90" if session.phase == "locked" else "#dae6f1",
                wraplength=2 * W - 32,
                justify="left",
            )
            self._last_status = text
        if session.phase in ("startup", "homing", "stopping_home", "pausing", "ending", "locked") or (
            session.phase == "running" and not session.running
        ):
            packet = session.robot.latest
            if packet is not None and self._last_live is not packet:
                self._last_live = packet
                self.update(packet, None, 0.0)
        elif self._updates:
            self.update(*self._updates.popleft())

    def rotate(self, angle):
        self.yaw += angle

    def update(self, sample, tcp, hz):
        if self.execution and threading.get_ident() != self._owner:
            self._updates.append((sample, tcp, hz))
            return
        from PIL import Image, ImageTk

        if self._dispatch is not None and not self.execution:
            state = ("status" in sample.metrics, self.window.focus_get() is not None)
            if state != self._bar_state:
                self._bar.configure(image=self._bars[state])
                self._bar_state = state
        if sample.state is None:
            self.history.clear()
            frame = np.zeros((2 * H + 76, W * 2, 3), dtype=np.uint8)
            label(frame, sample.metrics.get("error", "Waiting for a fresh observation"), 32, 100, RED)
        else:
            if tcp is None:
                self.history.clear()
            else:
                self.history.append(sample.state[12:15])
            frame = render(
                sample,
                tcp,
                self.history,
                self.center,
                self.yaw,
                hz,
                self.scale,
                self.gpu,
                self.execution,
                locked=self.execution and self._dispatch is not None and self._bar_state[0] == "locked",
            )
        self.photo = ImageTk.PhotoImage(Image.fromarray(frame))
        self.image.configure(image=self.photo)
        self.poll()

    def close(self):
        self._clear_keys()
        self._dispatch = None
        self.window.destroy()
