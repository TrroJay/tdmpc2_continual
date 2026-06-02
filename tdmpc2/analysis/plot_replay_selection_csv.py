import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = [
    ("return5", "Return 5-bin", "selected_return5", "tab:blue"),
    ("wm_topk", "WM top-k", "selected_wm_topk", "tab:red"),
    ("return5_wm", "Return bins + WM", "selected_return5_wm", "tab:green"),
]


def read_episode_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    data = {}
    numeric = [
        "return", "dynamics_error", "reward_error", "q_uncertainty", "wm_score",
        "selected_return5", "selected_wm_topk", "selected_return5_wm",
    ]
    for key in numeric:
        data[key] = np.array([float(row[key]) for row in rows])
    return data


def plot_stage(stage_dir):
    csv_path = stage_dir / "episode_metrics.csv"
    if not csv_path.exists():
        return
    stage = stage_dir.name.replace("stage_", "")
    data = read_episode_csv(csv_path)
    returns = data["return"]
    score = data["wm_score"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(returns, bins=40, alpha=0.35, label="all", color="gray", density=True)
    for _, label, mask_key, _ in METHODS:
        mask = data[mask_key].astype(bool)
        axes[0].hist(returns[mask], bins=40, alpha=0.45, label=label, density=True)
    axes[0].set_title(f"Stage {stage}: return distribution")
    axes[0].set_xlabel("episode return")
    axes[0].set_ylabel("density")
    axes[0].legend()

    axes[1].scatter(returns, score, s=8, alpha=0.25, color="gray", label="all")
    for _, label, mask_key, color in METHODS:
        mask = data[mask_key].astype(bool)
        axes[1].scatter(returns[mask], score[mask], s=14, alpha=0.55, label=label, color=color)
    axes[1].set_title(f"Stage {stage}: return vs WM score")
    axes[1].set_xlabel("episode return")
    axes[1].set_ylabel("WM joint score")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(stage_dir / "return_and_score.png", dpi=180)
    plt.close(fig)

    metric_names = ["dynamics_error", "reward_error", "q_uncertainty", "wm_score"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, metric_name in zip(axes.flatten(), metric_names):
        values = [data[metric_name]]
        labels = ["all"]
        for _, label, mask_key, _ in METHODS:
            mask = data[mask_key].astype(bool)
            values.append(data[metric_name][mask])
            labels.append(label)
        ax.boxplot(values, labels=labels, showfliers=False)
        ax.set_title(metric_name)
        ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(stage_dir / "metric_boxplots.png", dpi=180)
    plt.close(fig)


def read_summary(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            converted = dict(row)
            converted["stage"] = int(converted["stage"])
            for key, value in list(converted.items()):
                if key not in {"method", "task_counts"}:
                    try:
                        converted[key] = float(value)
                    except ValueError:
                        pass
            rows.append(converted)
    return rows


def plot_summary(out_dir):
    summary_path = out_dir / "summary.csv"
    if not summary_path.exists():
        return
    rows = read_summary(summary_path)
    stages = sorted(set(row["stage"] for row in rows))
    methods = ["all", "return5", "wm_topk", "return5_wm"]
    labels = {"all":"All", "return5":"Return 5-bin", "wm_topk":"WM top-k", "return5_wm":"Return bins + WM"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for metric, ax in zip(["return_mean", "wm_score_mean", "top20_return_frac"], axes):
        for method in methods:
            vals = [next(row for row in rows if row["stage"] == stage and row["method"] == method)[metric] for stage in stages]
            ax.plot(stages, vals, marker="o", label=labels[method])
        ax.set_title(metric)
        ax.set_xlabel("stage")
        ax.ticklabel_format(axis="x", style="plain")
    axes[0].set_ylabel("value")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "summary_curves.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    for stage_dir in sorted(out_dir.glob("stage_*")):
        plot_stage(stage_dir)
    plot_summary(out_dir)
    print(f"wrote plots under {out_dir}")


if __name__ == "__main__":
    main()
