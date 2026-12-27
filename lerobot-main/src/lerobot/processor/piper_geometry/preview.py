"""OpenCV drawing shared by the PiPER recording and inference previews (RGB)."""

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


def cloud_panel(
    xyz, colors, center, current, past=(), future=None, yaw=-0.55, status=None, vectors=False, *, span=None
):
    """Project one base-frame cloud, optionally drawing TCP rays and rollout paths."""
    panel = np.full((H, W, 3), (12, 23, 34), dtype=np.uint8)
    c, s = np.cos(yaw), np.sin(yaw)
    projection = np.array([[c, -s, 0], [s * 0.58, c * 0.58, -0.815]])
    # The recorder fits the entire crop even after rotation. Keep the rollout
    # view's original scale and grid when no workspace extent is supplied.
    scale = 470 if span is None else np.min([W - 20, H - 20] / (np.abs(projection) @ span))
    half = np.array([0.3, 0.3, 0.16]) if span is None else span / 2

    def project(p):
        return np.rint((np.asarray(p) - center) @ projection.T * scale + [W / 2, H / 2]).astype(np.int32)

    for ax in (0, 1):
        for delta in np.arange(-half[1 - ax], half[1 - ax] + 1e-6, 0.1):
            grid = np.array([[-half[ax], delta, -half[2]], [half[ax], delta, -half[2]]])
            if ax == 1:
                grid[:, :2] = grid[:, [1, 0]]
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
