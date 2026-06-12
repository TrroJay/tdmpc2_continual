"""CSV and WandB logging aligned with TD-MPC2 continual trainer fields."""

import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np


def _to_float(value):
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if hasattr(value, "item"):
        return float(value.item())
    return value


class BaselineLogger:
    def __init__(self, cfg: Dict, tasks: List[str], run_name: Optional[str] = None):
        self.cfg = cfg
        self.tasks = list(tasks)
        self.root = (
            Path(cfg["log_dir"])
            / cfg["method"]
            / str(cfg["seed"])
            / (run_name or cfg.get("config_name", "run"))
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self.rows = {"train": [], "eval": [], "continual_eval": []}
        self.fieldnames = {
            "train": self._fieldnames("train"),
            "eval": self._fieldnames("eval"),
            "continual_eval": self._fieldnames("continual_eval"),
        }
        self._csv_headers_written = set()
        self.wandb_run = None
        with (self.root / "config.json").open("w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, sort_keys=True)
        if cfg.get("enable_wandb", True):
            try:
                import wandb

                self.wandb_run = wandb.init(
                    project=cfg.get("wandb_project"),
                    entity=cfg.get("wandb_entity"),
                    group=cfg.get("wandb_group"),
                    name=run_name or f"{cfg['method']}-seed{cfg['seed']}",
                    tags=cfg.get("wandb_tags", []),
                    config=cfg,
                    reinit=True,
                )
            except Exception as exc:
                print(f"WandB disabled after init failure: {exc}")
                self.wandb_run = None

    def log(self, metrics: Dict, kind: str):
        row = {key: _to_float(value) for key, value in metrics.items()}
        self.rows.setdefault(kind, []).append(row)
        if self.cfg.get("save_csv", True):
            self._write_csv(kind)
        if self.wandb_run is not None:
            step = int(row.get("step", row.get("cl_total_steps", 0)))
            self.wandb_run.log(row, step=step)

    def log_continual_eval_snapshot(
        self, eval_metrics: Dict, x: int, active_env: int, phase: str, steps_per_task: int
    ):
        row = {
            "x": int(x),
            "step": int(eval_metrics.get("step", x)),
            "step_1": int(eval_metrics.get("step_1", 0)),
            "step_2": int(eval_metrics.get("step_2", 0)),
            "cl_total_steps": int(eval_metrics.get("cl_total_steps", x)),
            "train/active_env": int(active_env),
            "phase": phase,
            "experiment_id": int(self.cfg["seed"]),
            "steps_per_task": int(steps_per_task),
        }
        for task_idx, task in enumerate(self.tasks):
            row[f"test/stochastic/{task_idx}/{task}/success"] = _to_float(
                eval_metrics.get(f"eval/episode_success_t{task_idx}+{task}", np.nan)
            )
            row[f"test/stochastic/{task_idx}/{task}/return"] = _to_float(
                eval_metrics.get(f"eval/episode_reward_t{task_idx}+{task}", np.nan)
            )
        self.rows.setdefault("continual_eval", []).append(row)
        if self.cfg.get("save_csv", True):
            self._write_csv("continual_eval")

    def _write_csv(self, kind: str):
        rows = self.rows.get(kind, [])
        if not rows:
            return
        self._append_csv(kind, rows[-1])

    def _append_csv(self, kind: str, row: Dict):
        path = self.root / f"{kind}.csv"
        write_header = self._prepare_csv_header(path, kind)
        keys = self._ensure_fieldnames(kind, row, allow_extend=write_header)
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerow(row)

    def _prepare_csv_header(self, path: Path, kind: str) -> bool:
        if kind in self._csv_headers_written:
            return False
        self._csv_headers_written.add(kind)
        if not path.exists() or path.stat().st_size == 0:
            return True
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            existing_header = next(reader, None)
        if existing_header:
            self.fieldnames[kind] = existing_header
        return False

    def _ensure_fieldnames(self, kind: str, row: Dict, allow_extend: bool = True) -> List[str]:
        keys = self.fieldnames.setdefault(kind, [])
        if allow_extend:
            missing = sorted(key for key in row.keys() if key not in keys)
            if missing:
                keys.extend(missing)
        return keys

    def _fieldnames(self, kind: str) -> List[str]:
        common = ["step", "step_1", "step_2", "cl_total_steps", "episode", "train/task_idx"]
        per_task_train = []
        per_task_eval = []
        per_task_continual = []
        per_task_snapshot = []
        for task_idx, task in enumerate(self.tasks):
            per_task_train.extend(
                [f"train/episode_reward+{task}", f"train/episode_success+{task}"]
            )
            per_task_eval.extend(
                [
                    f"eval/episode_reward_t{task_idx}+{task}",
                    f"eval/episode_success_t{task_idx}+{task}",
                ]
            )
            per_task_continual.extend(
                [
                    f"continual/active_success+{task}",
                    f"continual/final_success+{task}",
                    f"continual/forgetting+{task}",
                ]
            )
            per_task_snapshot.extend(
                [
                    f"test/stochastic/{task_idx}/{task}/return",
                    f"test/stochastic/{task_idx}/{task}/success",
                ]
            )

        if kind == "train":
            return common + [
                "train/alpha",
                "train/alpha_loss",
                "train/pi_loss",
                "train/q1",
                "train/q2",
                "train/q_loss",
                "train/episode_reward",
                "train/episode_success",
            ] + per_task_train
        if kind == "eval":
            return common + [
                "eval/episode_reward_avg",
                "eval/episode_success_avg",
                "eval/episode_reward_seen_avg",
                "eval/episode_success_seen_avg",
                "continual/AP",
                "continual/FGT",
            ] + per_task_eval + per_task_continual
        if kind == "continual_eval":
            return [
                "x",
                "step",
                "step_1",
                "step_2",
                "cl_total_steps",
                "train/active_env",
                "phase",
                "experiment_id",
                "steps_per_task",
            ] + per_task_snapshot
        return []

    def _rewrite_csv(self, kind: str):
        rows = self.rows.get(kind, [])
        if not rows:
            return
        keys = self._ensure_fieldnames(kind, {key: None for row in rows for key in row.keys()})
        path = self.root / f"{kind}.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    def finish(self):
        if self.wandb_run is not None:
            self.wandb_run.finish()


def common_step_metrics(step_1: int, step_2: int, episode: int, task_idx: int) -> Dict:
    cl_total_steps = int(step_1 + step_2)
    return {
        "step": cl_total_steps,
        "step_1": int(step_1),
        "step_2": int(step_2),
        "cl_total_steps": cl_total_steps,
        "episode": int(episode),
        "train/task_idx": int(task_idx),
    }

