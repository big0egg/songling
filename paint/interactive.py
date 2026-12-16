"""One self-contained offline Plotly document with a shared camera."""

from html import escape

import numpy as np
import plotly.graph_objects as go
from matplotlib import colors
from matplotlib import pyplot as plt


def write_viewer(frame, raw, indices, view, dmax, reference, path):
    fig = go.Figure()
    label = "X %{x:.4f} m<br>Y %{y:.4f} m<br>Z %{z:.4f} m"
    dist = frame.distance[:, 3]
    scale = {"colorscale": "Viridis", "cmin": 0, "cmax": dmax}

    def dots(xyz, marker, tip=label, custom=None):
        fig.add_trace(
            go.Scatter3d(
                x=xyz[:, 0],
                y=xyz[:, 1],
                z=xyz[:, 2],
                mode="markers",
                marker=marker,
                customdata=custom,
                hovertemplate=tip + "<extra></extra>",
            )
        )

    # A bounded, reproducible subset keeps the HTML responsive. Static figures use every visible pixel.
    points, rgb = raw
    chosen = np.random.default_rng(0).choice(len(points), min(len(points), 40000), replace=False)
    dots(
        points[chosen].round(6),
        {"size": 1.65, "color": [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgb[chosen]]},
    )
    bottom, top = view["limits"][2]
    height = colors.Normalize(2 * bottom - top, top)(frame.xyz[:, 2])
    dots(frame.xyz, {"size": 3.3, "color": [colors.to_hex(c) for c in plt.get_cmap("Blues")(height)]})
    for subset in (indices, np.arange(len(dist))):
        vertices = np.full((len(subset), 3, 3), np.nan)
        vertices[:, 0] = frame.origin
        vertices[:, 1] = frame.xyz[subset]
        x, y, z = vertices.reshape(-1, 3).T
        fig.add_trace(
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="lines",
                connectgaps=False,
                hoverinfo="skip",
                line=dict(color=np.repeat(dist[subset], 3), width=2, **scale),
            )
        )
    dots(
        frame.xyz,
        dict(
            size=3,
            color=dist,
            showscale=True,
            **scale,
            colorbar={"title": "长度 (m)", "thickness": 15, "len": 0.65},
        ),
        "点 %{customdata[0]:.0f}<br>"
        + label
        + "<br>Δ (%{customdata[1]:.3f}, %{customdata[2]:.3f}, %{customdata[3]:.3f}) m"
        "<br>长度 %{customdata[4]:.4f} m",
        np.column_stack((np.arange(len(dist)), frame.distance)),
    )
    dots(
        frame.origin[None],
        {"size": 7, "color": "#db432c", "symbol": "diamond", "line": {"color": "white", "width": 2}},
        escape(reference) + "<br>" + label,
    )
    modes = [
        (f"原始点云 · {len(chosen):,}", [0]),
        (f"采样点云 · {len(dist)}", [1]),
        (f"矢量叠加 · {len(indices)}", [2, 4, 5]),
        (f"完整矢量 · {len(dist)}", [3, 4, 5]),
    ]
    buttons = []
    for name, layers in modes:
        visible = [i in layers for i in range(len(fig.data))]
        buttons.append({"label": name, "method": "restyle", "args": [{"visible": visible}]})
    for i, trace in enumerate(fig.data):
        trace.visible = i in modes[2][1]
    el, az = np.deg2rad([view["elev"], view["azim"]])
    eye = 1.85 * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    axes = {
        axis + "axis": {
            "title": axis.upper() + " (m)",
            "range": bounds,
            "nticks": 5,
            "tickfont": {"size": 11},
            "backgroundcolor": "#f6f9fc",
            "gridcolor": "#cedbe5",
            "showbackground": True,
        }
        for axis, bounds in zip("xyz", view["limits"], strict=True)
    }
    fig.update_layout(
        scene=dict(
            **axes,
            aspectmode="data",
            uirevision="shared-camera",
            camera={"eye": dict(zip("xyz", eye, strict=True)), "projection": {"type": "orthographic"}},
        ),
        title={
            "text": f"P02　/　帧 {frame.meta['frame_index']:06d}　/　{escape(reference)}",
            "x": 0.035,
            "y": 0.965,
        },
        font={"color": "#20384a", "size": 14},
        showlegend=False,
        margin={"l": 12, "r": 25, "t": 116, "b": 20},
        updatemenus=[
            {
                "buttons": buttons,
                "type": "buttons",
                "direction": "right",
                "active": 2,
                "x": 0.02,
                "xanchor": "left",
                "y": 1,
                "yanchor": "bottom",
                "pad": {"b": 6},
            }
        ],
    )
    fig.write_html(
        path,
        include_plotlyjs=True,
        config={"displaylogo": False, "scrollZoom": True, "responsive": True},
        auto_open=False,
    )
