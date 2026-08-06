import dataclasses
import os
import datetime
import json
import re

import numpy as np
import pandas as pd
from termcolor import colored

from common import TASK_SET


CONSOLE_FORMAT = [
    ("iteration", "I", "int"),
    ("episode", "E", "int"),
    ("step", "I", "int"),
    ("global_iteration", "GI", "int"),
    ("episode_reward", "R", "float"),
    ("episode_success", "S", "float"),
    ("elapsed_time", "T", "time"),
]

CAT_TO_COLOR = {
    "pretrain": "yellow",
    "train": "blue",
    "dynamic_maintain": "blue",
    "eval": "green",
    "cw_train": "magenta",
    "cw_eval": "cyan",
    "glob_train": "magenta",
    "glob_eval": "cyan",
    "glob_eval_policy_only": "cyan",
    "all_eval": "cyan",
}


def make_dir(dir_path):
    """Create directory if it does not already exist."""
    try:
        os.makedirs(dir_path)
    except OSError:
        pass
    return dir_path


def print_run(cfg):
    """
    Pretty-printing of current run information.
    Logger calls this method at initialization.
    """
    prefix, color, attrs = "  ", "green", ["bold"]

    def _limstr(s, maxlen=36):
        return str(s[:maxlen]) + "..." if len(str(s)) > maxlen else s

    def _pprint(k, v):
        print(
            prefix + colored(f'{k.capitalize()+":":<15}', color, attrs=attrs),
            _limstr(v),
        )

    observations = ", ".join([str(v) for v in cfg.obs_shape.values()])
    kvs = [
        ("task", cfg.task_title),
        ("steps", f"{int(cfg.steps):,}"),
        ("observations", observations),
        ("actions", cfg.action_dim),
        ("experiment", cfg.exp_name),
    ]
    w = np.max([len(_limstr(str(kv[1]))) for kv in kvs]) + 25
    div = "-" * w
    print(div)
    for k, v in kvs:
        _pprint(k, v)
    print(div)


def cfg_to_group(cfg, return_list=False):
    """
    Return a wandb-safe group name for logging.
    Optionally returns group name as list.
    """
    lst = [cfg.task, re.sub("[^0-9a-zA-Z]+", "-", cfg.exp_name)]
    return lst if return_list else "-".join(lst)


class VideoRecorder:
    """Utility class for logging evaluation videos."""

    def __init__(self, cfg, wandb, fps=15):
        self.cfg = cfg
        self._save_dir = make_dir(cfg.work_dir / "eval_video")
        self._wandb = wandb
        self.fps = fps
        self.frames = []
        self.enabled = False

    def init(self, env, enabled=True):
        self.frames = []
        self.enabled = self._save_dir and self._wandb and enabled
        self.record(env)

    def record(self, env):
        if self.enabled:
            self.frames.append(env.render())

    def save(self, step, key="videos/eval_video"):
        if self.enabled and len(self.frames) > 0:
            frames = np.stack(self.frames)
            return self._wandb.log(
                {
                    key: self._wandb.Video(
                        frames.transpose(0, 3, 1, 2), fps=self.fps, format="mp4"
                    )
                },
                step=step,
            )


class Logger:
    """Primary logging object. Logs either locally or using wandb."""

    def __init__(self, cfg):
        self._log_dir = make_dir(cfg.work_dir)
        self._model_dir = make_dir(self._log_dir / "models")
        self._save_csv = cfg.save_csv
        self._save_agent = cfg.save_agent
        self._save_checkpoint_steps = cfg.save_checkpoint_steps
        self._save_buffer = cfg.save_buffer
        self._group = cfg_to_group(cfg)
        self._seed = cfg.seed
        self.cfg = cfg
        self._eval = []
        self._continual_eval_rows = []
        self._continual_eval_path = self._log_dir / "continual_eval.csv"
        self._continual_metrics_path = self._log_dir / "continual_metrics.csv"
        self._continual_per_task_metrics_path = self._log_dir / "continual_metrics_per_task.csv"
        print_run(cfg)
        self.project = cfg.get("wandb_project", "none")
        self.entity = cfg.get("wandb_entity", "none")
        if not cfg.enable_wandb or self.project == "none" or self.entity == "none":
            print(colored("Wandb disabled.", "blue", attrs=["bold"]))
            cfg.save_agent = False
            cfg.save_video = False
            self._wandb = None
            self._video = None
            return
        os.environ["WANDB_SILENT"] = "true" if cfg.wandb_silent else "false"
        import wandb

        exp_name = f"{cfg.exp_name}_{cfg.task}_seed{cfg.seed}"
        wandb_init_kwargs = dict(
            project=self.project,
            entity=self.entity,
            name=exp_name,
            group=self._group,
            tags=cfg_to_group(cfg, return_list=True) + [f"seed:{cfg.seed}"],
            dir=self._log_dir,
            config=dataclasses.asdict(cfg),
        )
        wandb_id = cfg.get("wandb_id", None)
        if wandb_id not in {None, "", "???"}:
            wandb_init_kwargs["id"] = str(wandb_id)
        wandb_resume = cfg.get("wandb_resume", None)
        if wandb_resume not in {None, "", "???"}:
            wandb_init_kwargs["resume"] = str(wandb_resume)
        wandb.init(**wandb_init_kwargs)

        print(colored("Logs will be synced with wandb.", "blue", attrs=["bold"]))

        self._wandb = wandb
        self._wandb.define_metric("train/*", step_metric="step_1")
        self._wandb.define_metric("eval/*", step_metric="step_1")
        self._wandb.define_metric("dynamic_maintain/*", step_metric="step_1")
        self._wandb.define_metric("glob_train/*", step_metric="step_2")
        self._wandb.define_metric("glob_eval/*", step_metric="step_2")
        self._wandb.define_metric("glob_eval_policy_only/*", step_metric="step_2")
        self._wandb.define_metric("all_eval/*", step_metric="all_eval_step")
        self._wandb.define_metric("step_1", hidden=True)
        self._wandb.define_metric("step_2", hidden=True)
        self._wandb.define_metric("all_eval_step", hidden=True)

        self._video = (
            VideoRecorder(cfg, self._wandb) if self._wandb and cfg.save_video else None
        )

    @staticmethod
    def _to_scalar(value):
        if value is None:
            return np.nan
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
        if hasattr(value, "item"):
            try:
                return float(value.item())
            except Exception:
                pass
        try:
            return float(value)
        except Exception:
            return np.nan

    
    
    @staticmethod
    def _safe_nanmean(values):
        arr = np.asarray(list(values), dtype=np.float64)
        if arr.size == 0 or np.all(np.isnan(arr)):
            return np.nan
        return float(np.nanmean(arr))

    def log_continual_eval_snapshot(self, eval_metrics, x, active_env, phase="eval", tasks=None):
        """Save dense eval snapshots for continual metrics computed after training."""
        if eval_metrics is None:
            return

        tasks = tasks or list(getattr(self.cfg, "tasks", []))
        if len(tasks) == 0:
            return

        row = {
            "x": int(self._to_scalar(x)) if np.isfinite(self._to_scalar(x)) else len(self._continual_eval_rows),
            "train/active_env": int(self._to_scalar(active_env))
            if np.isfinite(self._to_scalar(active_env))
            else -1,
            "phase": phase,
            "experiment_id": int(self._seed),
            "steps_per_task": int(getattr(self.cfg, "s_steps", 0)),
        }

        if "step" in eval_metrics:
            step_val = self._to_scalar(eval_metrics["step"])
            if np.isfinite(step_val):
                row["step"] = int(step_val)

        task_name_counts = {}
        for task_name in tasks:
            task_name_counts[task_name] = task_name_counts.get(task_name, 0) + 1

        for task_idx, task in enumerate(tasks):
            success_key_idx = f"episode_success_t{task_idx}+{task}"
            reward_key_idx = f"episode_reward_t{task_idx}+{task}"

            if success_key_idx in eval_metrics:
                success_val = eval_metrics.get(success_key_idx, np.nan)
            elif task_name_counts.get(task, 0) == 1:
                success_val = eval_metrics.get(f"episode_success+{task}", np.nan)
            else:
                success_val = np.nan

            if reward_key_idx in eval_metrics:
                reward_val = eval_metrics.get(reward_key_idx, np.nan)
            elif task_name_counts.get(task, 0) == 1:
                reward_val = eval_metrics.get(f"episode_reward+{task}", np.nan)
            else:
                reward_val = np.nan

            row[f"test/stochastic/{task_idx}/{task}/success"] = self._to_scalar(success_val)
            row[f"test/stochastic/{task_idx}/{task}/return"] = self._to_scalar(reward_val)

        self._continual_eval_rows.append(row)
        pd.DataFrame(self._continual_eval_rows).to_csv(self._continual_eval_path, index=False)

    def _load_baseline_success_by_task(self, tasks):
        """Load single-task baseline success for normalized FWT."""
        baseline_fp = getattr(self.cfg, "continual_baseline_csv", None)
        if baseline_fp is None:
            return {}, "No baseline file provided. Set cfg.continual_baseline_csv to compute normalized_FWT."
        if not os.path.exists(baseline_fp):
            return {}, f"Baseline file does not exist: {baseline_fp}"

        try:
            baseline = pd.read_csv(baseline_fp)
        except Exception as e:
            return {}, f"Failed to read baseline csv: {e}"

        by_task = {}

        if {"task", "success"}.issubset(set(baseline.columns)):
            for task in tasks:
                vals = pd.to_numeric(
                    baseline.loc[baseline["task"] == task, "success"], errors="coerce"
                ).dropna()
                if len(vals) > 0:
                    by_task[task] = float(vals.mean())

        for task_idx, task in enumerate(tasks):
            candidates = [
                f"test/stochastic/{task_idx}/{task}/success",
                f"test/stochastic/0/{task}/success",
                f"episode_success+{task}",
                task,
            ]
            for col in candidates:
                if col in baseline.columns:
                    vals = pd.to_numeric(baseline[col], errors="coerce").dropna()
                    if len(vals) > 0:
                        by_task[task] = float(vals.mean())
                        break

        if len(by_task) == 0:
            return {}, (
                "Could not parse per-task baseline success from baseline csv. "
                "Expected columns like task/success or test/stochastic/*/*/success."
            )

        return by_task, None

    def compute_and_save_continual_metrics(self):
        """Compute Performance / Forgetting / normalized_FWT from saved eval snapshots."""
        tasks = list(getattr(self.cfg, "tasks", []))
        if len(tasks) == 0:
            return None

        if len(self._continual_eval_rows) > 0:
            data = pd.DataFrame(self._continual_eval_rows)
        elif os.path.exists(self._continual_eval_path):
            data = pd.read_csv(self._continual_eval_path)
        else:
            return None

        if "x" not in data.columns:
            data["x"] = np.arange(len(data))
        if "train/active_env" not in data.columns:
            data["train/active_env"] = np.nan

        data = data.sort_values("x").reset_index(drop=True)

        success_cols = {
            task: f"test/stochastic/{task_idx}/{task}/success"
            for task_idx, task in enumerate(tasks)
        }
        for col in success_cols.values():
            if col not in data.columns:
                data[col] = np.nan

        tail_k = int(getattr(self.cfg, "continual_metrics_tail_k", 5))
        if tail_k <= 0:
            tail_k = 1

        data_at_end = data.tail(tail_k)

        final_success = {}
        active_success = {}
        forgetting_by_task = {}

        for task_idx, task in enumerate(tasks):
            col = success_cols[task]
            final_vals = pd.to_numeric(data_at_end[col], errors="coerce").dropna()
            final_success[task] = float(final_vals.mean()) if len(final_vals) > 0 else np.nan

            active_slice = data[data["train/active_env"] == task_idx][col]
            active_vals = pd.to_numeric(active_slice, errors="coerce").dropna()
            active_success[task] = float(active_vals.tail(tail_k).mean()) if len(active_vals) > 0 else np.nan

            if np.isfinite(active_success[task]) and np.isfinite(final_success[task]):
                forgetting_by_task[task] = active_success[task] - final_success[task]
            else:
                forgetting_by_task[task] = np.nan

        performance = self._safe_nanmean(final_success.values())
        forgetting = self._safe_nanmean(forgetting_by_task.values())

        single_policy_active_success = {}
        if "phase" in data.columns:
            single_data = data[data["phase"] == "single_eval"].copy()
        else:
            single_data = data.copy()

        for task_idx, task in enumerate(tasks):
            col = success_cols[task]
            single_active_slice = single_data[single_data["train/active_env"] == task_idx][col]
            single_active_vals = pd.to_numeric(single_active_slice, errors="coerce").dropna()
            single_policy_active_success[task] = (
                float(single_active_vals.tail(tail_k).mean()) if len(single_active_vals) > 0 else np.nan
            )

        baseline_success, baseline_err = self._load_baseline_success_by_task(tasks)
        normalized_fwt_by_task = {}
        for task in tasks:
            baseline_task = baseline_success.get(task, np.nan)
            current_task = single_policy_active_success.get(task, np.nan)
            if not np.isfinite(baseline_task) or not np.isfinite(current_task):
                normalized_fwt_by_task[task] = np.nan
                continue
            denom = 1.0 - baseline_task
            if abs(denom) < 1e-8:
                normalized_fwt_by_task[task] = np.nan
                continue
            normalized_fwt_by_task[task] = (current_task - baseline_task) / denom

        normalized_fwt = self._safe_nanmean(normalized_fwt_by_task.values())

        summary = {
            "performance": performance,
            "forgetting": forgetting,
            "normalized_fwt": normalized_fwt,
            "num_tasks": len(tasks),
            "tail_k": tail_k,
            "baseline_csv": getattr(self.cfg, "continual_baseline_csv", ""),
            "fwt_source": "single_policy_eval",
        }

        pd.DataFrame([summary]).to_csv(self._continual_metrics_path, index=False)

        per_task_rows = []
        for task_idx, task in enumerate(tasks):
            per_task_rows.append(
                {
                    "task_idx": task_idx,
                    "task": task,
                    "active_success": active_success.get(task, np.nan),
                    "fwt_single_success": single_policy_active_success.get(task, np.nan),
                    "final_success": final_success.get(task, np.nan),
                    "forgetting": forgetting_by_task.get(task, np.nan),
                    "baseline_success": baseline_success.get(task, np.nan),
                    "normalized_fwt": normalized_fwt_by_task.get(task, np.nan),
                }
            )
        pd.DataFrame(per_task_rows).to_csv(self._continual_per_task_metrics_path, index=False)

        if baseline_err is not None:
            print(colored(f"Warning: {baseline_err}", "yellow"))

        print(
            colored(
                (
                    f"Continual metrics saved to {self._continual_metrics_path} "
                    f"(performance={performance:.4f}, forgetting={forgetting:.4f}, normalized_fwt={normalized_fwt:.4f})"
                ),
                "green",
            )
        )

        if self._wandb:
            self._wandb.log(
                {
                    "continual/performance": performance,
                    "continual/forgetting": forgetting,
                    "continual/normalized_fwt": normalized_fwt,
                }
            )

        return summary

    @property
    def video(self):
        return self._video

    @property
    def model_dir(self):
        return self._model_dir

    def save_agent(self, agent=None, stage="final"):
        checkpoint_dir = make_dir(self._log_dir / "checkpoints" / f"stage_{stage}")

        if self._save_agent and agent is not None:
            try:
                agent_path = checkpoint_dir / f"agent_{stage}.pt"
                agent.save(agent_path)
                print(colored(f"Saved agent checkpoint to {agent_path}", "green"))

            except Exception as e:
                print(colored(f"Failed to save agent checkpoint: {e}", "red"))
                
    def save_buffer(self, buffer=None, buffer_glob=None, stage="final" ):
        # Save buffer data
        
        checkpoint_dir = make_dir(self._log_dir / "checkpoints" / f"stage_{stage}")
        
        if self._save_buffer and buffer is not None:
            try:
                buffer_path = checkpoint_dir / f"buffer_{stage}.pt"
                buffer.save_buffer(buffer_path, stage)
                print(colored(f"Saved buffer to {buffer_path}", "green"))

            except Exception as e:
                print(colored(f"Failed to save buffer: {e}", "red"))

        if self._save_buffer and buffer_glob is not None:
            try:
                buffer_glob_path = checkpoint_dir / f"glob_buffer_{stage}.pt"
                buffer_glob.save_buffer(buffer_glob_path, stage)
                print(
                    colored(
                        f"Saved global buffer to {buffer_glob_path}", "green"
                    )
                )

            except Exception as e:
                print(colored(f"Failed to save global buffer: {e}", "red"))

    def finish(self, agent=None, buffer=None, buffer_glob=None):
        try:
            self.save_agent(agent,stage="final")
        except Exception as e:
            print(colored(f"Failed to save model: {e}", "red"))
        try:
            self.save_buffer(buffer, buffer_glob, stage="final")
        except Exception as e:
            print(colored(f"Failed to save buffer: {e}", "red"))
        if getattr(self.cfg, "compute_continual_metrics", True):
            try:
                self.compute_and_save_continual_metrics()
            except Exception as e:
                print(colored(f"Failed to compute continual metrics: {e}", "red"))
        if self._wandb:
            self._wandb.finish()

    def save_checkpoint(self, stage, agent=None, buffer=None, buffer_glob=None):
        """
        Save checkpoint including agent model and buffer data.

        Args:
                stage: Training stage identifier (e.g., step number, task name)
                agent: Agent object to save model parameters
                buffer: Buffer object to save experience data
        """
        if not (self._save_agent or self._save_buffer):
            print(colored("Checkpoint saving is disabled in config.", "yellow"))
            return

        # Save agent model parameters
        self.save_agent(agent, stage)

        self.save_buffer(buffer, buffer_glob, stage)

        print(colored(f"Checkpoint saved for stage {stage}", "blue", attrs=["bold"]))

    def save_single_stage_checkpoint(
        self,
        stage,
        agent=None,
        buffer=None,
        buffer_glob=None,
        meta=None,
        save_optimizer=True,
    ):
        """
        Save a checkpoint after single-task training and before global-buffer merge.
        """
        if not (self._save_agent or self._save_buffer):
            print(colored("Checkpoint saving is disabled in config.", "yellow"))
            return

        checkpoint_dir = make_dir(
            self._log_dir / "checkpoints" / f"single_stage_{stage}"
        )

        if self._save_agent and agent is not None:
            try:
                agent_path = checkpoint_dir / f"agent_{stage}.pt"
                if hasattr(agent, "save_training_state"):
                    agent.save_training_state(
                        agent_path, save_optimizer=save_optimizer
                    )
                else:
                    agent.save(agent_path)
                print(
                    colored(
                        f"Saved single-stage agent checkpoint to {agent_path}",
                        "green",
                    )
                )
            except Exception as e:
                print(
                    colored(
                        f"Failed to save single-stage agent checkpoint: {e}",
                        "red",
                    )
                )

        if self._save_buffer and buffer is not None:
            try:
                buffer_path = checkpoint_dir / f"buffer_{stage}.pt"
                buffer.save_buffer(buffer_path, stage)
                print(
                    colored(
                        f"Saved single-stage buffer to {buffer_path}",
                        "green",
                    )
                )
            except Exception as e:
                print(colored(f"Failed to save single-stage buffer: {e}", "red"))

        if self._save_buffer and buffer_glob is not None:
            try:
                buffer_glob_path = checkpoint_dir / f"glob_buffer_before_{stage}.pt"
                buffer_glob.save_buffer(buffer_glob_path, stage)
                print(
                    colored(
                        f"Saved pre-merge global buffer to {buffer_glob_path}",
                        "green",
                    )
                )
            except Exception as e:
                print(
                    colored(
                        f"Failed to save pre-merge global buffer: {e}",
                        "red",
                    )
                )

        try:
            meta_path = checkpoint_dir / "meta.json"
            meta = dict(meta or {})
            meta["stage"] = stage
            meta["save_optimizer"] = bool(save_optimizer)
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, sort_keys=True)
            print(colored(f"Saved single-stage metadata to {meta_path}", "green"))
        except Exception as e:
            print(colored(f"Failed to save single-stage metadata: {e}", "red"))

        print(
            colored(
                f"Single-stage checkpoint saved for {stage}",
                "blue",
                attrs=["bold"],
            )
        )

    def _format(self, key, value, ty):
        if ty == "int":
            return f'{colored(key+":", "blue")} {int(value):,}'
        elif ty == "float":
            return f'{colored(key+":", "blue")} {value:.01f}'
        elif ty == "time":
            value = str(datetime.timedelta(seconds=int(value)))
            return f'{colored(key+":", "blue")} {value}'
        else:
            raise f"invalid log format type: {ty}"

    def _print(self, d, category):
        category = colored(category, CAT_TO_COLOR[category])
        pieces = [f" {category:<14}"]
        for k, disp_k, ty in CONSOLE_FORMAT:
            if k in d:
                pieces.append(f"{self._format(disp_k, d[k], ty):<22}")
        print("   ".join(pieces))

    def pprint_multitask(self, d, cfg):
        """Pretty-print evaluation metrics for multi-task training."""
        print(
            colored(
                f"Evaluated agent on {len(cfg.tasks)} tasks:", "yellow", attrs=["bold"]
            )
        )
        dmcontrol_reward = []
        metaworld_reward = []
        metaworld_success = []
        for k, v in d.items():
            if "+" not in k:
                continue
            task = k.split("+")[1]
            if task in TASK_SET["mt30"] and k.startswith("episode_reward"):  # DMControl
                dmcontrol_reward.append(v)
                print(colored(f"  {task:<22}\tR: {v:.01f}", "yellow"))
            elif (
                task in TASK_SET["mt80"] and task not in TASK_SET["mt30"]
            ):  # Meta-World
                if k.startswith("episode_reward"):
                    metaworld_reward.append(v)
                elif k.startswith("episode_success"):
                    metaworld_success.append(v)
                    print(colored(f"  {task:<22}\tS: {v:.02f}", "yellow"))
        dmcontrol_reward = np.nanmean(dmcontrol_reward)
        d["episode_reward+avg_dmcontrol"] = dmcontrol_reward
        print(
            colored(
                f'  {"dmcontrol":<22}\tR: {dmcontrol_reward:.01f}',
                "yellow",
                attrs=["bold"],
            )
        )
        if cfg.task == "mt80":
            metaworld_reward = np.nanmean(metaworld_reward)
            metaworld_success = np.nanmean(metaworld_success)
            d["episode_reward+avg_metaworld"] = metaworld_reward
            d["episode_success+avg_metaworld"] = metaworld_success
            print(
                colored(
                    f'  {"metaworld":<22}\tR: {metaworld_reward:.01f}',
                    "yellow",
                    attrs=["bold"],
                )
            )
            print(
                colored(
                    f'  {"metaworld":<22}\tS: {metaworld_success:.02f}',
                    "yellow",
                    attrs=["bold"],
                )
            )

    def pprint_continual(self, d, cfg, current_task=None, task_num=None):
        """
        Pretty-print evaluation metrics during continual training.

        Arguments:
                d: dict of metrics, expected to contain keys like 'episode_reward+<task>' and 'episode_success+<task>'.
                cfg: configuration object (provides task lists and task set info).
                current_task: (optional) index (1-based) of the currently training task for display.
                task_num: (optional) total number of tasks for display.
        """
        header = f"Evaluated agent on {len(cfg.tasks)} tasks"
        if current_task is not None and task_num is not None:
            header = f"{header} - seen {current_task}/{task_num} tasks"
        print(colored(header + ":", "yellow", attrs=["bold"]))

        metaworld_reward = []
        metaworld_success = []
        # Print per-task metrics; also collect lists for averages
        for k, v in d.items():
            if "+" not in k:
                continue
            task = k.split("+")[1]
            if task in TASK_SET["CW10"]:
                # Meta-World tasks: show reward or success appropriately
                if k.startswith("episode_reward"):
                    metaworld_reward.append(v)
                elif k.startswith("episode_success"):
                    metaworld_success.append(v)
                    print(colored(f"  {task:<22}\tS: {v:.02f}", "yellow"))

        # Compute and print averages similar to pprint_multitask
        if cfg.task == "CW5" or cfg.task == "CW10":
            metaworld_reward = (
                np.nanmean(metaworld_reward)
                if len(metaworld_reward) > 0
                else float("nan")
            )
            metaworld_success = (
                np.nanmean(metaworld_success)
                if len(metaworld_success) > 0
                else float("nan")
            )
            d["episode_reward+avg_metaworld"] = metaworld_reward
            d["episode_success+avg_metaworld"] = metaworld_success
            print(
                colored(
                    f'  {"metaworld":<22}\tR: {metaworld_reward:.01f}',
                    "yellow",
                    attrs=["bold"],
                )
            )
            print(
                colored(
                    f'  {"metaworld":<22}\tS: {metaworld_success:.02f}',
                    "yellow",
                    attrs=["bold"],
                )
            )

    def log(self, d, category="train"):
        """
        Args:
                d: dict of metrics to log
                category: one of 'pretrain', 'train', 'eval', 'glob_train', 'glob_eval', 'glob_eval_policy_only', 'all_eval'
        """
        assert category in CAT_TO_COLOR.keys(), f"invalid category: {category}"
        if self._wandb:
            _d = dict()
            if category in {
                "train",
                "eval",
                "dynamic_maintain",
            }:
                xkey = "step"
                _d["step_1"] = d[xkey]
            elif category == "pretrain":
                _d["step_1"] = d["iteration"]
            elif category in {"glob_train", "glob_eval", "glob_eval_policy_only"}:
                _d["step_2"] = d["step"]
            elif category == "all_eval":
                _d["all_eval_step"] = d["step"]
            for k, v in d.items():
                _d[category + "/" + k] = v  # category prefix
            self._wandb.log(_d)  #
        if category == "eval" and self._save_csv:
            reward_key = None
            if "episode_reward+avg_metaworld" in d:
                reward_key = "episode_reward+avg_metaworld"
            elif "episode_reward" in d:
                reward_key = "episode_reward"

            # 只有在找到了 step 和 reward_key 的情况下才保存
            if "step" in d and reward_key is not None:
                keys = ["step", reward_key]
                try:
                    self._eval.append(np.array([d[keys[0]], d[keys[1]]]))
                    pd.DataFrame(np.array(self._eval)).to_csv(
                        self._log_dir / "eval.csv",
                        header=["step", "avg_episode_reward"],
                        index=False,
                    )
                except KeyError as e:
                    print(
                        colored(
                            f"Warning: Failed to save to eval.csv. Missing key: {e}",
                            "red",
                        )
                    )
        if category not in {"dynamic_maintain"}:
            self._print(d, category)
