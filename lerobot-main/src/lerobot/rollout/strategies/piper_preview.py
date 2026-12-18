"""Four-panel shadow preview. Only display values are projected into screen coordinates."""

from collections import deque

import cv2
import numpy as np

INK = (218, 230, 241)
GREEN = (64, 232, 155)
RED = (255, 96, 90)
BLUE = (66, 157, 255)
YELLOW = (255, 206, 73)
W, H = 480, 360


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
    if status != "priming":
        path = project(np.vstack([current, future]))
        color = BLUE if status == "valid" else RED
        cv2.polylines(panel, [path], False, color, 2, cv2.LINE_AA)
        for pt in path[1:]:
            cv2.circle(panel, tuple(pt), 4, color, -1, cv2.LINE_AA)
    cv2.circle(panel, src, 6, GREEN, -1, cv2.LINE_AA)
    return panel


def render(sample, tcp, history, center, yaw, hz, scale, gpu):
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
            sample.xyz, colors, center, sample.state[12:15], history, tcp, yaw, m["status"], i == 1
        )
    for x, y, title in (
        (0, 0, "RGB   /   D435i"),
        (W, 0, "DEPTH   /   Z16"),
        (0, H, "XYZ   /   height"),
        (W, H, "TCP VECTORS   /   distance"),
    ):
        cv2.rectangle(frame, (x, y), (x + W - 1, y + 27), (15, 29, 43), -1)
        label(frame, title, x + 12, y + 19)
    label(frame, "SHADOW   /   TX disabled", 12, 2 * H + 23, GREEN)
    for i, (txt, color) in enumerate(
        [("TCP", GREEN), ("History", YELLOW), ("Predicted", BLUE), ("Blocked / late", RED)]
    ):
        label(frame, txt, 280 + 103 * i, 2 * H + 23, color)
    label(frame, "Arrows: rotate   Q: quit", 724, 2 * H + 23)
    network = "queued" if m["network_ms"] is None else f"{m['network_ms']:.1f} ms"
    label(
        frame,
        f"{hz:.1f} Hz   Step {m.get('action_index', 0) + 1}/8   {gpu} {m['vram_mib']:.0f} MiB   XYZ {m['geometry_ms']:.1f} ms"
        f"   Net {network}   Total {m['total_ms']:.1f} ms   {m['status'].upper()}",
        12,
        2 * H + 53,
        INK if m["status"] == "valid" else RED,
    )
    return frame


class ShadowPreview:
    def __init__(self, shutdown, geometry):
        import tkinter as tk

        import torch

        self.window = tk.Tk()
        self.window.title("PiPER    |    FlowDP3    /    Live shadow")
        self.window.protocol("WM_DELETE_WINDOW", shutdown.set)
        for key in ("<Escape>", "q", "Q"):
            self.window.bind(key, lambda _: shutdown.set())
        self.window.bind("<Left>", lambda _: self.rotate(-0.15))
        self.window.bind("<Right>", lambda _: self.rotate(0.15))
        self.image = tk.Label(self.window, borderwidth=0)
        self.image.pack()
        self.history = deque(maxlen=50)
        self.center = (geometry.lower + geometry.upper) / 2
        self.scale = geometry.depth_scale
        self.gpu = torch.cuda.get_device_name().replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "")
        self.yaw = -0.55

    def rotate(self, angle):
        self.yaw += angle

    def update(self, sample, tcp, hz):
        from PIL import Image, ImageTk

        if sample.state is None or tcp is None:
            self.history.clear()
            frame = np.zeros((2 * H + 76, W * 2, 3), dtype=np.uint8)
            label(frame, sample.metrics.get("error", "Waiting for two observations"), 32, 100, RED)
        else:
            if sample.metrics["status"] == "priming":
                self.history.clear()
            self.history.append(sample.state[12:15])
            frame = render(sample, tcp, self.history, self.center, self.yaw, hz, self.scale, self.gpu)
        self.photo = ImageTk.PhotoImage(Image.fromarray(frame))
        self.image.configure(image=self.photo)
        self.window.update()

    def close(self):
        self.window.destroy()
