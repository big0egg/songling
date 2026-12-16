"""Compare expert and rollout features from one trained FlowDP3 cloud encoder."""

import argparse
import csv
from pathlib import Path

import numpy as np


def extract_latest(policy, batch):
    """Call from an eval-mode runner, with the same processed inputs as the policy."""
    import torch

    if policy.training:
        raise ValueError("先将已加载训练权重的策略切换到 eval 模式")
    cfg = policy.config
    points = batch[cfg.cloud_key]
    expected = (cfg.n_obs_steps, *cfg.input_features[cfg.cloud_key].shape)
    if points.ndim != 4 or tuple(points.shape[1:]) != expected:
        raise ValueError(f"期望点云观测窗口 [B,T,N,C]，其中 (T,N,C) 为 {expected}")
    with torch.inference_mode():
        # Mirror FlowDP3Policy.encode_observation, before concatenating the state branch.
        encoded = policy.cloud_encoder(points.flatten(0, 1))
        if encoded.shape != (points.shape[0] * cfg.n_obs_steps, 64) or not torch.isfinite(encoded).all():
            raise ValueError("期望每帧一个有限的 64 维点云特征")
        return encoded.reshape(points.shape[0], cfg.n_obs_steps, 64)[:, -1].float().cpu().numpy()


def save_features(path, *, features, episode, step, progress, model_id, success=None):
    """One source per file. Use a checkpoint digest plus a weight variant as model_id."""
    features = np.asarray(features, dtype=np.float32)
    if success is None:
        success = np.full(len(features), -1)
    data = {
        "features": features,
        "episode": np.asarray(episode, dtype=str),
        "step": np.asarray(step),
        "progress": np.asarray(progress),
        "success": np.asarray(success),
        "model_id": np.asarray(model_id),
    }
    validate(data)
    with Path(path).open("xb") as f:
        np.savez_compressed(f, **data)


def validate(data):
    n = len(data["features"])
    if (
        not n
        or data["features"].shape != (n, 64)
        or not np.isfinite(data["features"]).all()
        or not isinstance(data["model_id"].item(), str)
        or not data["model_id"].item().strip()
    ):
        raise ValueError("需要非空的 [N,64] 有限特征和模型标识")
    if any(data[k].shape != (n,) for k in ("episode", "step", "progress", "success")):
        raise ValueError("元数据必须与特征逐行对应")
    progress = data["progress"]
    if (
        np.any(data["episode"] == "")
        or not np.isfinite(progress).all()
        or np.any((progress < 0) | (progress > 1))
        or not np.isin(data["success"], [-1, 0, 1]).all()
        or not np.issubdtype(data["step"].dtype, np.integer)
        or np.any(data["step"] < 0)
    ):
        raise ValueError("进度应在 [0,1]，成败取 -1/0/1，决策步为非负整数")


def read_features(path):
    with np.load(path, allow_pickle=False) as cache:
        data = dict(cache)
    validate(data)
    return data


def balanced(expert, rollout, seed):
    """Downsample only the plotted points. Keep all experts for the 64-D reference."""
    rng = np.random.default_rng(seed)
    data = {
        k: np.concatenate([expert[k], rollout[k]])
        for k in ("features", "episode", "step", "progress", "success")
    }
    data["source"] = np.repeat(["expert", "rollout"], [len(expert["step"]), len(rollout["step"])])
    data["stage"] = np.minimum((3 * data["progress"]).astype(int), 2)
    ids = []
    for s in range(3):
        groups = [
            np.flatnonzero((data["stage"] == s) & (data["source"] == name)) for name in ("expert", "rollout")
        ]
        n = min(map(len, groups))
        for group in groups:
            ids.extend(rng.choice(group, size=n, replace=False))
    if len(ids) < 4:
        raise ValueError("两个来源在相同任务阶段的样本不足")
    rng.shuffle(ids)
    return data, np.asarray(ids)


def distances(data, selected, k):
    """Mean kNN distances in original feature space. Exclude the query's expert trajectory."""
    from sklearn.neighbors import NearestNeighbors

    output = np.full(len(selected), np.nan)
    for stage in range(3):
        base = (data["source"] == "expert") & (data["stage"] == stage)
        group = np.where(data["source"][selected] == "expert", data["episode"][selected], "")
        for ep in np.unique(group[data["stage"][selected] == stage]):
            query = np.flatnonzero((group == ep) & (data["stage"][selected] == stage))
            pool = data["features"][base & (data["episode"] != ep)] if ep else data["features"][base]
            if len(pool) >= k:
                model = NearestNeighbors(n_neighbors=k).fit(pool)
                output[query] = model.kneighbors(data["features"][selected[query]])[0].mean(axis=1)
    return output


def main():
    if __package__:
        from . import plotting as style
    else:
        import plotting as style
    from matplotlib import pyplot as plt
    from sklearn.manifold import TSNE

    parser = argparse.ArgumentParser(description="同一训练模型的专家与闭环点云特征 t-SNE")
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--perplexity", type=float, nargs="+", default=[30])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--neighbors", type=int, default=5)
    args = parser.parse_args()
    expert, rollout = read_features(args.expert), read_features(args.rollout)
    if expert["model_id"].item() != rollout["model_id"].item():
        parser.error("两份特征必须来自同一组权重和预处理")
    data, selected = balanced(expert, rollout, args.seed)
    if args.neighbors < 1 or not all(0 < p < len(selected) for p in args.perplexity):
        parser.error(f"近邻数需为正，perplexity 必须小于平衡后的样本数 {len(selected)}")
    knn = distances(data, selected, args.neighbors)
    out = style.output_dir(args.output_dir)
    style.configure()
    sample = {k: v[selected] for k, v in data.items()}
    src, stage, result = sample["source"], sample["stage"], sample["success"]
    panels = [
        ("样本来源", [(src == "expert", "专家", style.TEAL), (src == "rollout", "闭环", "#c05a29")]),
        (
            "任务进度",
            [
                (stage == i, name, color)
                for i, (name, color) in enumerate(
                    [("前段", "#375d9b"), ("中段", "#9870af"), ("后段", "#d28922")]
                )
            ],
        ),
        (
            "闭环结果",
            [(src == "expert", "专家", "#c8d1da")]
            + [
                ((src == "rollout") & (result == i), name, color)
                for i, name, color in [
                    (0, "失败", style.RED),
                    (1, "成功", style.TEAL),
                    (-1, "未知", "#73669a"),
                ]
            ],
        ),
    ]
    for p in args.perplexity:
        xy = TSNE(
            n_components=2, perplexity=p, random_state=args.seed, init="pca", learning_rate="auto"
        ).fit_transform(sample["features"])
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained", sharex=True, sharey=True)
        for ax, (title, groups) in zip(axes, panels, strict=True):
            for mask, name, color in groups:
                if mask.any():
                    ax.scatter(*xy[mask].T, s=11, color=color, alpha=0.72, linewidths=0, label=name)
            ax.set(title=title, xticks=[], yticks=[], aspect="equal")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0), ncol=4, frameon=False, fontsize=9)
        stem = f"tsne_p{p:g}".replace(".", "_")
        style.save(fig, out / stem, 220)
        with (out / f"{stem}.csv").open("x", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            fields = ["source", "episode", "step", "progress", "stage", "success"]
            writer.writerow(fields + ["x", "y", "expert_knn_64d"])
            for i, point in enumerate(xy):
                writer.writerow(
                    [sample[key][i] for key in fields] + list(point) + [knn[i] if np.isfinite(knn[i]) else ""]
                )
    style.write_json(
        out / "manifest.json",
        {
            "model_id": expert["model_id"].item(),
            "seed": args.seed,
            "perplexity": args.perplexity,
            "samples": len(selected),
            "neighbors": args.neighbors,
            "expert": str(args.expert),
            "rollout": str(args.rollout),
        },
    )


if __name__ == "__main__":
    main()
