"""Capture paired D435i frames, keeping only aggregate statistics. No robot or image storage."""

import argparse
import json
import time
from pathlib import Path

import numpy as np


def percentile(values: list, p: float) -> float:
    return round(float(np.percentile(values, p)), 5)


def check(seconds: float) -> dict:
    import pyrealsense2 as rs

    if not 1 <= seconds <= 600:
        raise ValueError("duration must be 1 to 600 seconds")
    context = rs.context()
    devices = [
        d
        for d in context.query_devices()
        if "d435i" in d.get_info(rs.camera_info.name).lower()
    ]
    if len(devices) != 1:
        raise RuntimeError(f"Expected exactly one D435i, found {len(devices)}")
    device = devices[0]
    config = rs.config()
    config.enable_device(device.get_info(rs.camera_info.serial_number))
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    pipe = rs.pipeline(context)
    profile = pipe.start(config)
    try:
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        result = {
            "model": device.get_info(rs.camera_info.name),
            "usb": device.get_info(rs.camera_info.usb_type_descriptor),
            "resolution": [640, 480],
            "requested_fps": 30,
            "depth_scale_m": scale,
        }
        for channel, label in ((rs.stream.depth, "depth"), (rs.stream.color, "color")):
            k = profile.get_stream(channel).as_video_stream_profile().get_intrinsics()
            result[label] = {
                "fx": k.fx,
                "fy": k.fy,
                "cx": k.ppx,
                "cy": k.ppy,
                "model": str(k.model),
                "coeffs": k.coeffs,
            }
        for _ in range(30):
            pipe.wait_for_frames(3000)
        numbers = {"depth": [], "color": []}
        stamps = {"depth": [], "color": []}
        domains = {"depth": set(), "color": set()}
        arrivals = []
        invalid = []
        cloud_counts = []
        projector = rs.pointcloud()
        incomplete = 0
        start = time.monotonic()
        while time.monotonic() - start < seconds:
            frames = pipe.wait_for_frames(3000)
            now = time.monotonic()
            depth = frames.get_depth_frame()
            color = frames.get_color_frame()
            if not depth or not color:
                incomplete += 1
                continue
            arrivals.append(now)
            for name, frame in (("depth", depth), ("color", color)):
                numbers[name].append(frame.get_frame_number())
                stamps[name].append(frame.get_timestamp())
                domains[name].add(str(frame.get_frame_timestamp_domain()))
            image = np.asanyarray(depth.get_data())
            rgb = np.asanyarray(color.get_data())
            if (
                image.shape != (480, 640)
                or image.dtype != np.uint16
                or rgb.shape != (480, 640, 3)
                or rgb.dtype != np.uint8
            ):
                raise ValueError("unexpected RGB-D format")
            invalid.append(100 * (1 - np.count_nonzero(image) / image.size))
            points = projector.calculate(depth)
            xyz = np.asarray(points.get_vertices()).view(np.float32).reshape(-1, 3)
            z = xyz[:, 2]
            valid = np.isfinite(xyz).all(axis=1) & (z > 0)
            cloud_counts.append(int(valid.sum()))
            if not cloud_counts[-1] or cloud_counts[-1] != np.count_nonzero(image):
                raise ValueError("empty or incomplete depth point cloud")
            if len(arrivals) == 1:
                result["first_cloud_valid_points"] = cloud_counts[-1]
                np.testing.assert_allclose(
                    z[valid], image.ravel()[valid] * scale, atol=1e-5
                )
                intrinsics = (
                    profile.get_stream(rs.stream.depth)
                    .as_video_stream_profile()
                    .get_intrinsics()
                )
                for index in np.flatnonzero(valid)[::2048]:
                    v, u = divmod(int(index), image.shape[1])
                    expected = rs.rs2_deproject_pixel_to_point(
                        intrinsics, [u, v], float(image[v, u]) * scale
                    )
                    np.testing.assert_allclose(xyz[index], expected, atol=1e-5)
        if len(arrivals) < 2:
            raise RuntimeError("insufficient paired frames")
        result.update(
            duration_s=round(time.monotonic() - start, 3),
            pairs=len(arrivals),
            clouds=len(cloud_counts),
            min_cloud_valid_points=min(cloud_counts),
            incomplete=incomplete,
            paired_hz=round((len(arrivals) - 1) / (arrivals[-1] - arrivals[0]), 3),
            invalid_depth_pct_mean=round(float(np.mean(invalid)), 4),
            invalid_depth_pct_p95=percentile(invalid, 95),
        )
        for name, frame_numbers in numbers.items():
            diff = np.diff(frame_numbers)
            result[name].update(
                clock=sorted(domains[name]),
                skipped_frame_numbers=int(np.maximum(diff - 1, 0).sum()),
                repeated=int((diff == 0).sum()),
                backwards=int((diff < 0).sum()),
                timestamp_non_increasing=int((np.diff(stamps[name]) <= 0).sum()),
            )
        if len(domains["color"]) == 1 and domains["color"] == domains["depth"]:
            skew = np.abs(np.subtract(stamps["color"], stamps["depth"]))
            result["timestamp_gap_ms"] = {
                "p50": percentile(skew, 50),
                "p95": percentile(skew, 95),
                "max": percentile(skew, 100),
                "over_10ms": int((skew > 10).sum()),
            }
        else:
            result["timestamp_gap_ms"] = None
        return result
    finally:
        pipe.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = json.dumps(check(args.seconds), indent=2, allow_nan=False)
    print(report)
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            f.write(report + "\n")


if __name__ == "__main__":
    main()
