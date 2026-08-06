#!/usr/bin/env python3
"""Compute CW10 continual-learning metrics from local logs.

Metric convention used here:
- final_success: final_all_eval only.
- active_success: last tail_k glob_eval points while the task is active.
- fwt_single_success: last tail_k single_eval points while the task is active.
- normalized_fwt: (fwt_single_success - single-task baseline) / (1 - baseline).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from wandb.proto import wandb_internal_pb2 as wandb_pb
from wandb.sdk.internal.datastore import DataStore


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "analysis" / "cw10_metrics"
TAIL_K = 5
TASKS = [
    "mw-hammer",
    "mw-push-wall",
    "mw-faucet-close",
    "mw-push-back",
    "mw-stick-pull",
    "mw-handle-press-side",
    "mw-push",
    "mw-shelf-place",
    "mw-window-close",
    "mw-peg-unplug-side",
]

CONTINUAL_RUNS = {
    "CW10_14_topk_3loss": {
        1: "logs/CW10/1/CW10_14_topk_3loss",
        42: "logs/CW10/42/CW10_14_topk_3loss_seed42_rerun_gpu1",
        1337: "logs/CW10/1337/CW10_14_topk_3loss",
    },
    "CW10_15_one_policy_wm_topk": {
        1: "logs/CW10/1/CW10_15_one_policy_wm_topk",
        42: "logs/CW10/42/CW10_15_one_policy_wm_topk",
        1337: "logs/CW10/1337/CW10_15_one_policy_wm_topk",
    },
    "CW10_17_reservoir_limited": {
        1: "logs/CW10/1/CW10_17_reservoir_limited",
        42: "logs/CW10/42/CW10_17_reservoir_limited",
        1337: "logs/CW10/1337/CW10_17_reservoir_limited",
    },
}

RESET_BASELINE_RUNS = {
    1: "logs/CW10/1/CW10_16_single_stage_reset_per_task/original_tdmpc2_per_task.csv",
    4: "logs/CW10/4/CW10_16_single_stage_reset_per_task/original_tdmpc2_per_task.csv",
    1337: "logs/CW10/1337/CW10_16_single_stage_reset_per_task/original_tdmpc2_per_task.csv",
}

CW10_15_RECOVERY_WANDB = {
    42: "logs/CW10/42/CW10_15_one_policy_wm_topk/wandb/run-20260715_114159-mnr20imk/run-mnr20imk.wandb",
    1337: "logs/CW10/1337/CW10_15_one_policy_wm_topk/wandb/run-20260715_113914-5qtej8y8/run-5qtej8y8.wandb",
}

SUCCESS_RE = re.compile(r"^(?P<prefix>eval|glob_eval)/episode_success_t(?P<idx>\d+)\+(?P<task>.+)$")


def success_col(task_idx: int, task: str) -> str:
    return f"test/stochastic/{task_idx}/{task}/success"


def safe_mean(values: list[float]) -> float:
    arr = np.asarray([v for v in values if pd.notna(v)], dtype=float)
    if arr.size == 0:
        return math.nan
    return float(np.nanmean(arr))


def parse_wandb_value(item: Any) -> Any:
    if getattr(item, "value_json", ""):
        try:
            return json.loads(item.value_json)
        except json.JSONDecodeError:
            return item.value_json
    return None


def parse_wandb_key(item: Any) -> str:
    if getattr(item, "key", ""):
        return item.key
    nested_key = list(getattr(item, "nested_key", []))
    return "/".join(nested_key)


def read_wandb_history(wandb_path: Path) -> pd.DataFrame:
    ds = DataStore()
    ds.open_for_scan(str(wandb_path))
    rows: list[dict[str, Any]] = []
    record_idx = 0
    while True:
        data = ds.scan_data()
        if data is None:
            break
        record_idx += 1
        record = wandb_pb.Record()
        record.ParseFromString(data)
        if not record.history.item:
            continue
        row = {"_record_idx": record_idx}
        for item in record.history.item:
            key = parse_wandb_key(item)
            if key:
                row[key] = parse_wandb_value(item)
        rows.append(row)
    return pd.DataFrame(rows)


def wandb_history_to_eval_rows(history: pd.DataFrame, seed: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, hist_row in history.iterrows():
        keys = [
            k
            for k in hist_row.index
            if isinstance(k, str) and SUCCESS_RE.match(k) and pd.notna(hist_row.get(k))
        ]
        if not keys:
            continue

        prefixes = sorted({SUCCESS_RE.match(k).group("prefix") for k in keys})
        for prefix in prefixes:
            prefix_keys = [k for k in keys if k.startswith(prefix + "/")]
            task_indices = sorted(int(SUCCESS_RE.match(k).group("idx")) for k in prefix_keys)
            if not task_indices:
                continue

            if prefix == "eval":
                phase = "single_eval"
                active_env = task_indices[-1]
            else:
                phase = "glob_eval"
                active_env = max(task_indices) - 1
                active_env = max(0, min(active_env, len(TASKS) - 1))

            out = {
                "x": hist_row.get("_step", hist_row.get("_record_idx", np.nan)),
                "train/active_env": active_env,
                "phase": phase,
                "experiment_id": seed,
                "source": "wandb_recovery",
            }
            for key in prefix_keys:
                match = SUCCESS_RE.match(key)
                task_idx = int(match.group("idx"))
                task = match.group("task")
                if task_idx < len(TASKS) and task == TASKS[task_idx]:
                    out[success_col(task_idx, task)] = hist_row.get(key, np.nan)
            rows.append(out)

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("x").reset_index(drop=True)


def load_continual_eval(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "continual_eval.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    df["source"] = "continual_eval"
    return df


def load_reset_baselines() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for seed, rel_path in RESET_BASELINE_RUNS.items():
        path = ROOT / rel_path
        if not path.exists():
            continue
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            rows.append(
                {
                    "method": "CW10_16_single_stage_reset_per_task",
                    "seed": int(row.get("seed", seed)),
                    "task_idx": int(row["task_idx"]),
                    "task": row["task"],
                    "baseline_success": float(row["success"]),
                    "baseline_return": float(row["return"]),
                    "path": str(path.relative_to(ROOT)),
                }
            )
    per_seed = pd.DataFrame(rows)
    if per_seed.empty:
        return per_seed, pd.DataFrame()
    by_task = (
        per_seed.groupby(["task_idx", "task"], as_index=False)
        .agg(
            baseline_success_mean=("baseline_success", "mean"),
            baseline_success_std=("baseline_success", "std"),
            baseline_num_seeds=("seed", "nunique"),
        )
        .sort_values("task_idx")
    )
    return per_seed, by_task


def compute_one_run(
    method: str,
    seed: int,
    run_dir: Path,
    baseline_by_task: pd.DataFrame,
    recovered_rows: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    data = load_continual_eval(run_dir)
    if recovered_rows is not None and not recovered_rows.empty:
        data = pd.concat([recovered_rows, data], ignore_index=True, sort=False)

    if data.empty:
        return {
            "method": method,
            "seed": seed,
            "status": "missing_continual_eval",
            "path": str(run_dir.relative_to(ROOT)),
        }, pd.DataFrame()

    for task_idx, task in enumerate(TASKS):
        col = success_col(task_idx, task)
        if col not in data.columns:
            data[col] = np.nan

    final_rows = data[data.get("phase") == "final_all_eval"].copy()
    complete = not final_rows.empty
    final_row = final_rows.tail(1) if complete else pd.DataFrame()

    baseline_lookup = {
        int(row.task_idx): float(row.baseline_success_mean)
        for row in baseline_by_task.itertuples(index=False)
    }

    per_task_rows = []
    for task_idx, task in enumerate(TASKS):
        col = success_col(task_idx, task)

        if complete:
            final_vals = pd.to_numeric(final_row[col], errors="coerce").dropna().tolist()
            final_success = safe_mean(final_vals)
        else:
            final_success = math.nan

        active_glob = data[
            (data.get("phase") == "glob_eval")
            & (pd.to_numeric(data.get("train/active_env"), errors="coerce") == task_idx)
        ].copy()
        active_vals = pd.to_numeric(active_glob[col], errors="coerce").dropna().tail(TAIL_K).tolist()
        active_success = safe_mean(active_vals)

        single_data = data[
            (data.get("phase") == "single_eval")
            & (pd.to_numeric(data.get("train/active_env"), errors="coerce") == task_idx)
        ].copy()
        fwt_vals = pd.to_numeric(single_data[col], errors="coerce").dropna().tail(TAIL_K).tolist()
        fwt_single_success = safe_mean(fwt_vals)

        baseline_success = baseline_lookup.get(task_idx, math.nan)
        raw_fwt_delta = (
            fwt_single_success - baseline_success
            if math.isfinite(fwt_single_success) and math.isfinite(baseline_success)
            else math.nan
        )
        denom = 1.0 - baseline_success if math.isfinite(baseline_success) else math.nan
        normalized_fwt = (
            raw_fwt_delta / denom
            if math.isfinite(raw_fwt_delta) and math.isfinite(denom) and abs(denom) >= 1e-8
            else math.nan
        )
        forgetting = (
            active_success - final_success
            if math.isfinite(active_success) and math.isfinite(final_success)
            else math.nan
        )

        per_task_rows.append(
            {
                "method": method,
                "seed": seed,
                "task_idx": task_idx,
                "task": task,
                "active_success": active_success,
                "fwt_single_success": fwt_single_success,
                "final_success": final_success,
                "forgetting": forgetting,
                "baseline_success_mean": baseline_success,
                "raw_fwt_delta": raw_fwt_delta,
                "normalized_fwt": normalized_fwt,
                "active_num_points": len(active_vals),
                "fwt_num_points": len(fwt_vals),
                "final_num_points": len(final_vals) if complete else 0,
                "recovered": bool(
                    recovered_rows is not None
                    and not recovered_rows.empty
                    and (
                        recovered_rows[
                            (recovered_rows.get("train/active_env") == task_idx)
                            & (recovered_rows.get("phase").isin(["single_eval", "glob_eval"]))
                        ].shape[0]
                        > 0
                    )
                ),
                "path": str(run_dir.relative_to(ROOT)),
            }
        )

    per_task = pd.DataFrame(per_task_rows)
    summary = {
        "method": method,
        "seed": seed,
        "status": "complete" if complete else "incomplete_no_final_all_eval",
        "final_success": safe_mean(per_task["final_success"].tolist()),
        "active_success": safe_mean(per_task["active_success"].tolist()),
        "forgetting": safe_mean(per_task["forgetting"].tolist()),
        "fwt_single_success": safe_mean(per_task["fwt_single_success"].tolist()),
        "raw_fwt_delta": safe_mean(per_task["raw_fwt_delta"].tolist()),
        "normalized_fwt": safe_mean(per_task["normalized_fwt"].tolist()),
        "num_tasks_with_final": int(per_task["final_success"].notna().sum()),
        "num_tasks_with_active": int(per_task["active_success"].notna().sum()),
        "num_tasks_with_fwt": int(per_task["fwt_single_success"].notna().sum()),
        "num_tasks_with_normalized_fwt": int(per_task["normalized_fwt"].notna().sum()),
        "num_eval_rows": int(len(data)),
        "num_recovered_rows": int(0 if recovered_rows is None else len(recovered_rows)),
        "path": str(run_dir.relative_to(ROOT)),
    }
    return summary, per_task


def main() -> None:
    reset_per_seed, baseline_by_task = load_reset_baselines()
    reset_summary = (
        reset_per_seed.groupby("seed", as_index=False)
        .agg(final_success=("baseline_success", "mean"), num_tasks=("task_idx", "nunique"))
        .assign(
            method="CW10_16_single_stage_reset_per_task",
            status="single_task_baseline",
            active_success=np.nan,
            forgetting=np.nan,
            fwt_single_success=np.nan,
            raw_fwt_delta=np.nan,
            normalized_fwt=np.nan,
            num_tasks_with_final=lambda df: df["num_tasks"],
            num_tasks_with_active=0,
            num_tasks_with_fwt=0,
            num_tasks_with_normalized_fwt=0,
            num_eval_rows=0,
            num_recovered_rows=0,
            path="original_tdmpc2_per_task.csv",
        )
    )

    summaries = []
    per_task_frames = []

    recovered_cache: dict[int, pd.DataFrame] = {}
    for seed, rel_wandb in CW10_15_RECOVERY_WANDB.items():
        wandb_path = ROOT / rel_wandb
        if wandb_path.exists():
            history = read_wandb_history(wandb_path)
            recovered = wandb_history_to_eval_rows(history, seed=seed)
            recovered_cache[seed] = recovered
            recovered.to_csv(OUT_DIR / f"cw10_15_seed{seed}_wandb_recovered_eval_rows.csv", index=False)

    for method, runs in CONTINUAL_RUNS.items():
        for seed, rel_dir in runs.items():
            recovered = recovered_cache.get(seed) if method == "CW10_15_one_policy_wm_topk" else None
            summary, per_task = compute_one_run(
                method=method,
                seed=seed,
                run_dir=ROOT / rel_dir,
                baseline_by_task=baseline_by_task,
                recovered_rows=recovered,
            )
            summaries.append(summary)
            if not per_task.empty:
                per_task_frames.append(per_task)

    summary_df = pd.concat([pd.DataFrame(summaries), reset_summary], ignore_index=True, sort=False)
    per_task_df = pd.concat(per_task_frames, ignore_index=True, sort=False)

    complete_summary = summary_df[
        summary_df["status"].isin(["complete", "single_task_baseline"])
    ].copy()
    aggregate = (
        complete_summary.groupby("method", as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            final_success_mean=("final_success", "mean"),
            final_success_std=("final_success", "std"),
            forgetting_mean=("forgetting", "mean"),
            forgetting_std=("forgetting", "std"),
            fwt_single_success_mean=("fwt_single_success", "mean"),
            fwt_single_success_std=("fwt_single_success", "std"),
            raw_fwt_delta_mean=("raw_fwt_delta", "mean"),
            raw_fwt_delta_std=("raw_fwt_delta", "std"),
            normalized_fwt_mean=("normalized_fwt", "mean"),
            normalized_fwt_std=("normalized_fwt", "std"),
        )
        .sort_values("method")
    )

    reset_per_seed.to_csv(OUT_DIR / "cw10_16_reset_baseline_per_task.csv", index=False)
    baseline_by_task.to_csv(OUT_DIR / "cw10_16_reset_baseline_by_task.csv", index=False)
    summary_df.to_csv(OUT_DIR / "cw10_metrics_by_seed.csv", index=False)
    per_task_df.to_csv(OUT_DIR / "cw10_metrics_per_task.csv", index=False)
    aggregate.to_csv(OUT_DIR / "cw10_metrics_aggregate.csv", index=False)

    print("Wrote:")
    for name in [
        "cw10_16_reset_baseline_per_task.csv",
        "cw10_16_reset_baseline_by_task.csv",
        "cw10_metrics_by_seed.csv",
        "cw10_metrics_per_task.csv",
        "cw10_metrics_aggregate.csv",
    ]:
        print(f"  {OUT_DIR / name}")
    print()
    print("Aggregate:")
    print(aggregate.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    print("By seed:")
    print(
        summary_df[
            [
                "method",
                "seed",
                "status",
                "final_success",
                "forgetting",
                "fwt_single_success",
                "raw_fwt_delta",
                "normalized_fwt",
                "num_tasks_with_final",
                "num_tasks_with_active",
                "num_tasks_with_fwt",
                "num_tasks_with_normalized_fwt",
                "num_recovered_rows",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )


if __name__ == "__main__":
    main()
