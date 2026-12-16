"""Shared headless figure layout and output helpers."""

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

INK = "#172738"
MUTED = "#465e72"
RED = "#db432c"
TEAL = "#007c7a"


def configure():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    cjk = next(
        (
            font
            for font in (
                "Droid Sans Fallback",
                "Noto Sans CJK SC",
                "Noto Sans CJK JP",
                "Microsoft YaHei",
                "SimHei",
                "PingFang SC",
            )
            if font in installed
        ),
        None,
    )
    mpl.rcParams.update(
        {
            "font.family": ["DejaVu Sans"] + ([cjk] if cjk else []),
            "font.size": 10,
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.edgecolor": "#afbfcb",
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "grid.color": "#dce4ea",
            "grid.linewidth": 0.65,
            "figure.facecolor": "white",
        }
    )


def output_dir(path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"输出目录非空，请换用新目录 {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def save(fig, path, dpi):
    try:
        for ext in ("png", "pdf"):
            fig.savefig(path.with_suffix("." + ext), dpi=dpi)
    finally:
        plt.close(fig)


def axes3d(ax, limits, elev, azim):
    from matplotlib.ticker import MaxNLocator

    ax.set_proj_type("ortho")
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect([hi - lo for lo, hi in limits], zoom=0.93)
    for axis, label in zip((ax.xaxis, ax.yaxis, ax.zaxis), "XYZ", strict=True):
        axis.set_pane_color((0.975, 0.984, 0.99, 1))
        axis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
        axis.set_label_text(label + " (m)")
        axis.set_tick_params(labelsize=8, pad=0)
    ax.set(xlim=limits[0], ylim=limits[1], zlim=limits[2])
