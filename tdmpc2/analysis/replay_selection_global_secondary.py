import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:
    plt = None
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import math
from common.buffer import process_buffer_file
from common.layers import api_model_conversion
from common.world_model import WorldModel


DEFAULT_RUN_DIR = (
    "/root/bayes-tmp/liaoyuan/code/tdmpc2_continual_diff/tdmpc2/logs/CW10/1/"
    "CW10_8_3loss_return5_limited_carry_seed1"
)
DEFAULT_STAGES = [200000, 600000, 1000000, 1400000, 1800000]


class Config(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


def _unwrap_wandb_config(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    cfg = {}
    for key, value in raw.items():
        if key.startswith("_"):
            continue
        if isinstance(value, dict) and "value" in value:
            cfg[key] = value["value"]
    return Config(**cfg)


def find_wandb_config(run_dir):
    matches = sorted(Path(run_dir).glob("wandb/run-*/files/config.yaml"))
    if not matches:
        raise FileNotFoundError(f"No wandb config found under {run_dir}")
    return matches[-1]


class AnalysisAgent:
    def __init__(self, model, device):
        self.model = model
        self.device = device


def load_agent(cfg, agent_path, device):
    model = WorldModel(cfg).to(device)
    state = torch.load(agent_path, map_location=device, weights_only=False)
    state = state["model"] if isinstance(state, dict) and "model" in state else state
    state = api_model_conversion(model.state_dict(), state)
    model.load_state_dict(state)
    model.eval()
    return AnalysisAgent(model, device)


def pct_rank(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, n)
    return ranks


def return_bins(returns, num_bins):
    returns = np.asarray(returns, dtype=np.float64)
    if len(returns) == 0:
        return np.zeros(0, dtype=np.int64)
    r_min, r_max = float(np.min(returns)), float(np.max(returns))
    if np.isclose(r_min, r_max):
        return np.zeros(len(returns), dtype=np.int64)
    edges = np.linspace(r_min, r_max, num_bins + 1)
    return np.digitize(returns, edges[1:-1], right=False).astype(np.int64)


def select_return_stratified(returns, num_select, num_bins, rng):
    n = len(returns)
    num_select = min(int(num_select), n)
    if num_select <= 0:
        return np.array([], dtype=np.int64)
    if num_select == n:
        return np.arange(n, dtype=np.int64)

    bin_ids = return_bins(returns, num_bins)
    non_empty = [np.flatnonzero(bin_ids == b) for b in range(num_bins)]
    non_empty = [idx for idx in non_empty if len(idx) > 0]
    if not non_empty:
        return np.sort(rng.choice(n, size=num_select, replace=False))

    base = num_select // len(non_empty)
    rem = num_select % len(non_empty)
    selected = []
    selected_mask = np.zeros(n, dtype=bool)
    for i, idx in enumerate(non_empty):
        quota = base + (1 if i < rem else 0)
        quota = min(quota, len(idx))
        if quota <= 0:
            continue
        chosen = rng.choice(idx, size=quota, replace=False)
        selected.append(chosen)
        selected_mask[chosen] = True

    num_selected = int(selected_mask.sum())
    if num_selected < num_select:
        remaining = np.flatnonzero(~selected_mask)
        fill = rng.choice(remaining, size=num_select - num_selected, replace=False)
        selected.append(fill)

    return np.sort(np.unique(np.concatenate(selected)))


def select_topk(scores, num_select):
    num_select = min(int(num_select), len(scores))
    if num_select <= 0:
        return np.array([], dtype=np.int64)
    order = np.argsort(np.asarray(scores))[::-1]
    return np.sort(order[:num_select])


def select_return_bins_wm(returns, scores, num_select, num_bins):
    n = len(returns)
    num_select = min(int(num_select), n)
    if num_select <= 0:
        return np.array([], dtype=np.int64)
    if num_select == n:
        return np.arange(n, dtype=np.int64)

    bin_ids = return_bins(returns, num_bins)
    non_empty = [np.flatnonzero(bin_ids == b) for b in range(num_bins)]
    non_empty = [idx for idx in non_empty if len(idx) > 0]
    if not non_empty:
        return select_topk(scores, num_select)

    selected = []
    selected_mask = np.zeros(n, dtype=bool)
    base = num_select // len(non_empty)
    rem = num_select % len(non_empty)
    scores = np.asarray(scores)
    for i, idx in enumerate(non_empty):
        quota = min(base + (1 if i < rem else 0), len(idx))
        if quota <= 0:
            continue
        local = idx[np.argsort(scores[idx])[::-1][:quota]]
        selected.append(local)
        selected_mask[local] = True

    num_selected = int(selected_mask.sum())
    if num_selected < num_select:
        remaining = np.flatnonzero(~selected_mask)
        fill = remaining[np.argsort(scores[remaining])[::-1][: num_select - num_selected]]
        selected.append(fill)

    return np.sort(np.unique(np.concatenate(selected)))


@torch.no_grad()
def compute_episode_metrics(agent, td_seq, cfg, chunk_eps):
    device = agent.device
    e_total = int(td_seq.shape[0])
    returns = torch.nan_to_num(td_seq["reward"], nan=0.0).sum(dim=1).cpu().numpy()
    task_ids = td_seq["task"][:, 0].to(torch.long).cpu().numpy()

    dyn_err = np.zeros(e_total, dtype=np.float64)
    rew_err = np.zeros(e_total, dtype=np.float64)
    q_unc = np.zeros(e_total, dtype=np.float64)

    for start in range(0, e_total, chunk_eps):
        end = min(start + chunk_eps, e_total)
        obs = td_seq["obs"][start:end].to(device)
        action = td_seq["action"][start:end].to(device)
        reward = td_seq["reward"][start:end].to(device)
        task = td_seq["task"][start:end].to(device)

        z = agent.model.encode(obs, task)
        z_curr = z[:, :-1]
        z_next = z[:, 1:]
        action_curr = action[:, 1:]
        reward_curr = reward[:, 1:].reshape(-1, 1)
        e_chunk, l_minus_1, latent_dim = z_curr.shape

        z_curr_flat = z_curr.reshape(-1, latent_dim)
        z_next_flat = z_next.reshape(-1, latent_dim)
        action_flat = action_curr.reshape(-1, action_curr.shape[-1])
        task_flat = task[:, :-1].reshape(-1).to(torch.long)

        z_pred = agent.model.next(z_curr_flat, action_flat, task_flat)
        dyn = torch.mean((z_pred - z_next_flat) ** 2, dim=-1).view(e_chunk, l_minus_1)

        rew_logits = agent.model.reward(z_curr_flat, action_flat, task_flat)
        rew = math.soft_ce(rew_logits, reward_curr, cfg).view(e_chunk, l_minus_1)

        q_logits = agent.model.Q(z_curr_flat, action_flat, task_flat, return_type="all")
        q_values = math.two_hot_inv(q_logits.flatten(0, 1), cfg).view(
            cfg.num_q, -1
        )
        q_var = q_values.var(dim=0, unbiased=False).view(e_chunk, l_minus_1)

        dyn_err[start:end] = dyn.mean(dim=1).detach().cpu().numpy()
        rew_err[start:end] = rew.mean(dim=1).detach().cpu().numpy()
        q_unc[start:end] = q_var.mean(dim=1).detach().cpu().numpy()

        del obs, action, reward, task, z, z_pred, rew_logits, q_logits
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "return": returns,
        "task": task_ids,
        "dynamics_error": dyn_err,
        "reward_error": rew_err,
        "q_uncertainty": q_unc,
    }


def summarize(stage, method, idx, metrics, top_return_threshold, bottom_return_threshold):
    row = {"stage": stage, "method": method, "count": len(idx)}
    for key in ("return", "dynamics_error", "reward_error", "q_uncertainty", "wm_score"):
        values = np.asarray(metrics[key])[idx]
        row[f"{key}_mean"] = float(np.mean(values)) if len(values) else np.nan
        row[f"{key}_median"] = float(np.median(values)) if len(values) else np.nan
        row[f"{key}_std"] = float(np.std(values)) if len(values) else np.nan
        row[f"{key}_min"] = float(np.min(values)) if len(values) else np.nan
        row[f"{key}_max"] = float(np.max(values)) if len(values) else np.nan
    returns = np.asarray(metrics["return"])[idx]
    row["top20_return_frac"] = float(np.mean(returns >= top_return_threshold)) if len(idx) else np.nan
    row["bottom20_return_frac"] = float(np.mean(returns <= bottom_return_threshold)) if len(idx) else np.nan
    tasks = np.asarray(metrics["task"])[idx]
    row["task_counts"] = json.dumps(
        {int(t): int((tasks == t).sum()) for t in sorted(set(tasks.tolist()))},
        sort_keys=True,
    )
    return row


def write_episode_csv(path, stage, metrics, selections):
    keys = [
        "episode_idx",
        "stage",
        "task",
        "return",
        "dynamics_error",
        "reward_error",
        "q_uncertainty",
        "rank_dynamics",
        "rank_reward",
        "rank_q",
        "wm_score",
        "selected_return5",
        "selected_wm_topk",
        "selected_return5_wm",
    ]
    selected_masks = {
        name: np.zeros(len(metrics["return"]), dtype=bool) for name in selections
    }
    for name, idx in selections.items():
        selected_masks[name][idx] = True

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for i in range(len(metrics["return"])):
            writer.writerow(
                {
                    "episode_idx": i,
                    "stage": stage,
                    "task": int(metrics["task"][i]),
                    "return": float(metrics["return"][i]),
                    "dynamics_error": float(metrics["dynamics_error"][i]),
                    "reward_error": float(metrics["reward_error"][i]),
                    "q_uncertainty": float(metrics["q_uncertainty"][i]),
                    "rank_dynamics": float(metrics["rank_dynamics"][i]),
                    "rank_reward": float(metrics["rank_reward"][i]),
                    "rank_q": float(metrics["rank_q"][i]),
                    "wm_score": float(metrics["wm_score"][i]),
                    "selected_return5": int(selected_masks["return5"][i]),
                    "selected_wm_topk": int(selected_masks["wm_topk"][i]),
                    "selected_return5_wm": int(selected_masks["return5_wm"][i]),
                }
            )


def plot_stage(stage_dir, stage, metrics, selections):
    if plt is None:
        return
    returns = np.asarray(metrics["return"])
    score = np.asarray(metrics["wm_score"])
    methods = [
        ("return5", "Return 5-bin"),
        ("wm_topk", "WM top-k"),
        ("return5_wm", "Return bins + WM"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].hist(returns, bins=40, alpha=0.35, label="all", color="gray", density=True)
    for key, label in methods:
        axes[0].hist(
            returns[selections[key]],
            bins=40,
            alpha=0.45,
            label=label,
            density=True,
        )
    axes[0].set_title(f"Stage {stage}: return distribution")
    axes[0].set_xlabel("episode return")
    axes[0].set_ylabel("density")
    axes[0].legend()

    axes[1].scatter(returns, score, s=8, alpha=0.25, color="gray", label="all")
    colors = {"return5": "tab:blue", "wm_topk": "tab:red", "return5_wm": "tab:green"}
    for key, label in methods:
        axes[1].scatter(
            returns[selections[key]],
            score[selections[key]],
            s=14,
            alpha=0.55,
            label=label,
            color=colors[key],
        )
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
        data = [metrics[metric_name]]
        labels = ["all"]
        for key, label in methods:
            data.append(np.asarray(metrics[metric_name])[selections[key]])
            labels.append(label)
        ax.boxplot(data, labels=labels, showfliers=False)
        ax.set_title(metric_name)
        ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(stage_dir / "metric_boxplots.png", dpi=180)
    plt.close(fig)


def write_summary_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(out_dir, rows):
    if plt is None:
        return
    stages = sorted(set(int(row["stage"]) for row in rows))
    methods = ["all", "return5", "wm_topk", "return5_wm"]
    labels = {
        "all": "All",
        "return5": "Return 5-bin",
        "wm_topk": "WM top-k",
        "return5_wm": "Return bins + WM",
    }

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for metric, ax in zip(
        ["return_mean", "wm_score_mean", "top20_return_frac"], axes
    ):
        for method in methods:
            vals = [
                next(row for row in rows if row["stage"] == stage and row["method"] == method)[
                    metric
                ]
                for stage in stages
            ]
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
    parser.add_argument("--run-dir", default=DEFAULT_RUN_DIR)
    parser.add_argument("--stages", nargs="+", type=int, default=DEFAULT_STAGES)
    parser.add_argument("--num-select", type=int, default=200)
    parser.add_argument("--num-return-bins", type=int, default=5)
    parser.add_argument("--chunk-eps", type=int, default=128)
    parser.add_argument(
        "--out-dir",
        default="analysis_outputs/replay_selection_global_secondary",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--score-weights", nargs=3, type=float, default=[0.45, 0.25, 0.30], metavar=("DYN", "REWARD", "Q"))
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir) / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = _unwrap_wandb_config(find_wandb_config(run_dir))
    cfg.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
    device = torch.device(args.device)

    summary_rows = []
    for stage in args.stages:
        print(f"[stage {stage}] loading agent and buffer")
        stage_dir = out_dir / f"stage_{stage}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        agent_path = run_dir / "checkpoints" / f"stage_{stage}" / f"agent_{stage}.pt"
        buffer_path = run_dir / "checkpoints" / f"stage_{stage}" / f"glob_buffer_{stage}.pt"
        if not agent_path.exists():
            raise FileNotFoundError(agent_path)
        if not buffer_path.exists():
            raise FileNotFoundError(buffer_path)

        agent = load_agent(cfg, agent_path, device)
        td_seq, _ = process_buffer_file(
            buffer_path,
            task_index=None,
            target_len=cfg.episode_length + 1,
        )
        print(f"[stage {stage}] episodes={td_seq.shape[0]}, length={td_seq.shape[1]}")

        metrics = compute_episode_metrics(agent, td_seq, cfg, args.chunk_eps)
        metrics["rank_dynamics"] = pct_rank(metrics["dynamics_error"])
        metrics["rank_reward"] = pct_rank(metrics["reward_error"])
        metrics["rank_q"] = pct_rank(metrics["q_uncertainty"])
        w_dyn, w_reward, w_q = args.score_weights
        metrics["wm_score"] = (
            w_dyn * metrics["rank_dynamics"]
            + w_reward * metrics["rank_reward"]
            + w_q * metrics["rank_q"]
        )

        rng = np.random.default_rng(args.seed + stage)
        selections = {
            "return5": select_return_stratified(
                metrics["return"], args.num_select, args.num_return_bins, rng
            ),
            "wm_topk": select_topk(metrics["wm_score"], args.num_select),
            "return5_wm": select_return_bins_wm(
                metrics["return"],
                metrics["wm_score"],
                args.num_select,
                args.num_return_bins,
            ),
        }

        write_episode_csv(stage_dir / "episode_metrics.csv", stage, metrics, selections)
        plot_stage(stage_dir, stage, metrics, selections)

        top_thr = float(np.quantile(metrics["return"], 0.8))
        bottom_thr = float(np.quantile(metrics["return"], 0.2))
        all_idx = np.arange(len(metrics["return"]))
        summary_rows.append(
            summarize(stage, "all", all_idx, metrics, top_thr, bottom_thr)
        )
        for method, idx in selections.items():
            summary_rows.append(summarize(stage, method, idx, metrics, top_thr, bottom_thr))

        del agent, td_seq
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_summary_csv(out_dir / "summary.csv", summary_rows)
    plot_summary(out_dir, summary_rows)
    print(f"wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
