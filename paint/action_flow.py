"""Capture and plot an actual offline FlowDP3 solver trace, without driving the robot."""

import argparse
import csv
from pathlib import Path

import numpy as np


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.array(value, dtype=np.float64, copy=True)


def block(value):
    x = array(value)
    if x.ndim == 3 and x.shape[0] == 1:
        x = x[0]
    if x.ndim != 2 or x.shape[0] != 16 or x.shape[1] not in (7, 10) or not np.isfinite(x).all():
        raise ValueError("需要单次预测的完整有限动作块 [16,7] 或 [16,10]")
    return x


class FlowTrace:
    """One solver invocation per instance. Record initial noise and every accepted update."""

    def __init__(self):
        self.times = []
        self.states = []
        self.velocities = []

    def record(self, time, state, velocity=None):
        t = float(array(time).item())
        x = block(state)
        if not np.isfinite(t) or (self.times and t <= self.times[-1]):
            raise ValueError("记录已接受的求解状态，推理时间应严格递增")
        if self.states and self.states[-1].shape != x.shape:
            raise ValueError("同一次预测的动作维数必须一致")
        if velocity is not None:
            if len(self.velocities) != len(self.states):
                raise ValueError("速度必须从初态起逐步记录")
            v = block(velocity)
            if v.shape != x.shape:
                raise ValueError("速度场与动作块形状不一致")
            self.velocities.append(v)
        self.times.append(t)
        self.states.append(x)

    def save(
        self, path, *, frame, model_id, action_key, decode, prediction, joint_to_tcp=None, measured_tcp=None
    ):
        """decode([16,A]) must use the trained policy's inverse action transform."""
        frame.validate()
        if len(self.times) < 3 or not model_id:
            raise ValueError("需要模型标识和至少初始、中间、最终三个真实状态")
        dim = self.states[0].shape[1]
        if {"action_joint": 7, "action_ee": 10}.get(action_key) != dim:
            raise ValueError("动作字段与 J7/E10 维数不一致")
        decoded = np.stack([block(decode(state.copy())) for state in self.states])
        if decoded.shape != (len(self.times), 16, dim):
            raise ValueError("逆变换不能改变动作块形状")
        predicted = array(prediction)
        if predicted.ndim == 3 and predicted.shape[0] == 1:
            predicted = predicted[0]
        if predicted.shape not in ((8, dim), (16, dim)) or not np.allclose(
            decoded[-1, : len(predicted)], predicted, rtol=0, atol=1e-5
        ):
            raise ValueError("最终物理动作与同一次推理从索引 0 开始的输出不一致")
        predicted = predicted[:8]
        if action_key == "action_joint":
            if joint_to_tcp is None or frame.reference != "G":
                raise ValueError("J7 需要对应的指尖工具变换和 P02 正运动学")
            positions = np.array([[array(joint_to_tcp(q[:6]))[:3] for q in chunk] for chunk in decoded])
        else:
            # E10 in this project contains absolute positions in the base frame.
            positions = decoded[:, :, :3]
        if positions.shape != (len(self.times), 16, 3) or not np.isfinite(positions).all():
            raise ValueError("动作位置应为 P02 基座系的有限 XYZ，单位 m")
        extra = {}
        if measured_tcp is not None:
            points = array(measured_tcp)
            if points.shape != (8, 3) or not np.isfinite(points).all():
                raise ValueError("实测轨迹需要同一决策对应的 8 步 TCP 坐标")
            extra["measured_tcp"] = points
        if self.velocities:
            if len(self.velocities) != len(self.times) - 1:
                raise ValueError("需要每条更新区间起点的速度，终态不再记录速度")
            extra["velocities"] = np.stack(self.velocities)
        with Path(path).open("xb") as f:
            np.savez_compressed(
                f,
                times=self.times,
                states=np.stack(self.states),
                decoded=decoded,
                positions=positions,
                prediction=predicted,
                action_key=action_key,
                model_id=model_id,
                scene=frame.xyz,
                origin=frame.origin,
                reference=frame.reference,
                frame_index=frame.meta["frame_index"],
                episode_id=frame.meta["episode_id"],
                calibration_id=frame.meta["calibration_id"],
                **extra,
            )


def main():
    if __package__:
        from . import plotting as style
    else:
        import plotting as style
    from matplotlib import pyplot as plt

    parser = argparse.ArgumentParser(description="绘制单次 FlowDP3 推理的真实噪声、中间状态和最终目标")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--elev", type=float, default=30)
    parser.add_argument("--azim", type=float, default=119)
    args = parser.parse_args()
    with np.load(args.trace, allow_pickle=False) as cache:
        data = dict(cache)
    times, scene, origin = data["times"], data["scene"], data["origin"]
    if (
        times.ndim != 1
        or len(times) < 3
        or not np.all(np.diff(times) > 0)
        or data["positions"].shape != (len(times), 16, 3)
        or not np.allclose(data["decoded"][-1, :8], data["prediction"], atol=1e-5, rtol=0)
    ):
        parser.error("无效的采样记录或最终输出不一致")
    path = data["positions"][:, :8]
    mid = 1 + int(np.argmin(np.abs(times[1:-1] - (times[0] + times[-1]) / 2)))
    ids = [0, mid, len(times) - 1]
    measured = data.get("measured_tcp", np.empty((0, 3)))
    all_points = np.vstack([scene, origin, path[ids].reshape(-1, 3), measured])
    if not np.isfinite(all_points).all():
        parser.error("轨迹存在非有限值")
    limits = np.column_stack([all_points.min(0) - 0.03, all_points.max(0) + 0.03])
    style.configure()
    out = style.output_dir(args.output_dir)
    fig = plt.figure(figsize=(15.5, 5.9))
    cmap = plt.cm.ScalarMappable(norm=plt.Normalize(1, 8), cmap="viridis")
    for n, i in enumerate(ids):
        ax = fig.add_subplot(1, 3, n + 1, projection="3d", computed_zorder=False)
        style.axes3d(ax, limits, args.elev, args.azim)
        ax.scatter(*scene.T, color="#90a6b7", alpha=0.29, s=5, linewidths=0, depthshade=False)
        if i:
            prev = path[ids[n - 1]]
            ax.quiver(
                *prev.T,
                *(path[i] - prev).T,
                color="#748799",
                alpha=0.62,
                linewidth=0.8,
                arrow_length_ratio=0.1,
            )
        ax.plot(*path[i].T, color=style.INK, lw=1.7)
        ax.scatter(*path[i].T, c=cmap.to_rgba(np.arange(1, 9)), s=38, depthshade=False)
        ax.scatter(*origin, color=style.RED, marker="*", s=90)
        if n == 2 and len(measured):
            ax.plot(*measured.T, color=style.RED, lw=1.5, linestyle="--", label="实测 TCP")
            ax.legend(frameon=False)
        label = ("初始噪声", "中间状态", "最终预测")[n]
        ax.set_title(f"{label}    t = {times[i]:.4f}")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.18, top=0.88, wspace=0.06)
    bar = fig.add_axes([0.31, 0.09, 0.38, 0.019])
    fig.colorbar(cmap, cax=bar, orientation="horizontal", label="预测步", ticks=range(1, 9))
    style.save(fig, out / "action_flow", 220)
    with (out / "path.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["update", "t", "prediction_step", "x_m", "y_m", "z_m"])
        for i, chunk in enumerate(path):
            for step, xyz in enumerate(chunk, start=1):
                writer.writerow([i, times[i], step, *xyz])
    meta = {
        k: data[k].item()
        for k in ("action_key", "model_id", "frame_index", "episode_id", "calibration_id", "reference")
    }
    style.write_json(
        out / "manifest.json",
        dict(
            **meta,
            trace=str(args.trace),
            updates=ids,
            times=times[ids].tolist(),
            measured=bool(len(measured)),
        ),
    )


if __name__ == "__main__":
    main()
