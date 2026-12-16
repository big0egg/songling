"""Shared native RGB8/Z16 stream configuration. Alignment is only used in preview."""

from contextlib import contextmanager

import numpy as np

if __package__:
    from . import solve as cal
else:
    import solve as cal

WIDTH, HEIGHT, FPS = 640, 480, 30


def extrinsics(value) -> np.ndarray:
    # librealsense exposes the rotation in column-major order.
    return cal.transform(
        np.asarray(value.rotation).reshape(3, 3, order="F"), value.translation
    )


def intrinsics(profile) -> dict:
    k = profile.as_video_stream_profile().get_intrinsics()
    return {
        "width": k.width,
        "height": k.height,
        "fx": k.fx,
        "fy": k.fy,
        "cx": k.ppx,
        "cy": k.ppy,
        "model": str(k.model),
        "coeffs": list(k.coeffs),
    }


@contextmanager
def camera(serial: str | None):
    import pyrealsense2 as rs

    ctx = rs.context()
    choices = [
        dev.get_info(rs.camera_info.serial_number)
        for dev in ctx.query_devices()
        if "d435i" in dev.get_info(rs.camera_info.name).lower()
    ]
    if serial:
        choices = [s for s in choices if s == serial]
    if len(choices) != 1:
        raise RuntimeError(f"匹配到 {len(choices)} 台 D435i，请检查设备或指定 --serial")
    cfg = rs.config()
    cfg.enable_device(choices[0])
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.rgb8, FPS)
    cfg.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    pipe = rs.pipeline(ctx)
    profile = pipe.start(cfg)
    try:
        color, depth = (
            profile.get_stream(rs.stream.color),
            profile.get_stream(rs.stream.depth),
        )
        meta = {
            "serial": choices[0],
            "fps": FPS,
            "color": intrinsics(color),
            "depth": intrinsics(depth),
            "depth_scale_m": profile.get_device()
            .first_depth_sensor()
            .get_depth_scale(),
            "T_C_D": extrinsics(depth.get_extrinsics_to(color)).tolist(),
        }
        yield pipe, meta
    finally:
        pipe.stop()
