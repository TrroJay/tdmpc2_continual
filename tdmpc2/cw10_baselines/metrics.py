"""Continual metrics for CW10 baseline CSV snapshots."""

from typing import Dict, List

import numpy as np


def nanmean(values):
    arr = np.asarray(list(values), dtype=np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return np.nan
    return float(np.nanmean(arr))


def eval_summary(tasks: List[str], rewards: List[float], successes: List[float], seen_until=None) -> Dict:
    metrics = {}
    for task_idx, task in enumerate(tasks):
        metrics[f"eval/episode_reward_t{task_idx}+{task}"] = float(rewards[task_idx])
        metrics[f"eval/episode_success_t{task_idx}+{task}"] = float(successes[task_idx])
    metrics["eval/episode_reward_avg"] = nanmean(rewards)
    metrics["eval/episode_success_avg"] = nanmean(successes)
    if seen_until is not None:
        seen_rewards = rewards[: seen_until + 1]
        seen_successes = successes[: seen_until + 1]
        metrics["eval/episode_reward_seen_avg"] = nanmean(seen_rewards)
        metrics["eval/episode_success_seen_avg"] = nanmean(seen_successes)
    return metrics


def compute_continual_metrics(snapshots: List[Dict], tasks: List[str], tail_k: int = 5) -> Dict:
    if not snapshots:
        return {}
    final_rows = snapshots[-tail_k:]
    final_success = {}
    active_success = {}
    forgetting = {}
    for task_idx, task in enumerate(tasks):
        col = f"test/stochastic/{task_idx}/{task}/success"
        final_success[task] = nanmean(row.get(col, np.nan) for row in final_rows)
        active_rows = [row for row in snapshots if row.get("train/active_env") == task_idx]
        active_success[task] = nanmean(row.get(col, np.nan) for row in active_rows[-tail_k:])
        if np.isfinite(final_success[task]) and np.isfinite(active_success[task]):
            forgetting[task] = active_success[task] - final_success[task]
        else:
            forgetting[task] = np.nan
    metrics = {
        "continual/AP": nanmean(final_success.values()),
        "continual/FGT": nanmean(forgetting.values()),
    }
    for task in tasks:
        metrics[f"continual/final_success+{task}"] = final_success[task]
        metrics[f"continual/active_success+{task}"] = active_success[task]
        metrics[f"continual/forgetting+{task}"] = forgetting[task]
    return metrics

