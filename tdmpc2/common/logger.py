import dataclasses
import os
import datetime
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
        self._eval = []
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
        wandb.init(
            project=self.project,
            entity=self.entity,
            name=exp_name,
            group=self._group,
            tags=cfg_to_group(cfg, return_list=True) + [f"seed:{cfg.seed}"],
            dir=self._log_dir,
            config=dataclasses.asdict(cfg),
        )

        print(colored("Logs will be synced with wandb.", "blue", attrs=["bold"]))

        self._wandb = wandb
        self._wandb.define_metric("train/*", step_metric="step_1")
        self._wandb.define_metric("eval/*", step_metric="step_1")
        self._wandb.define_metric("dynamic_maintain/*", step_metric="step_1")
        self._wandb.define_metric("glob_train/*", step_metric="step_2")
        self._wandb.define_metric("glob_eval/*", step_metric="step_2")
        self._wandb.define_metric("step_1", hidden=True)
        self._wandb.define_metric("step_2", hidden=True)

        self._video = (
            VideoRecorder(cfg, self._wandb) if self._wandb and cfg.save_video else None
        )

    @property
    def video(self):
        return self._video

    @property
    def model_dir(self):
        return self._model_dir

    def save_agent(self, agent=None, identifier="final"):
        if self._save_agent and agent:
            fp = self._model_dir / f"{str(identifier)}.pt"
            agent.save(fp)
            if self._wandb:
                artifact = self._wandb.Artifact(
                    self._group + "-" + str(self._seed) + "-" + str(identifier),
                    type="model",
                )
                artifact.add_file(fp)
                # self._wandb.log_artifact(artifact)

    def finish(self, agent=None):
        try:
            self.save_agent(agent)
        except Exception as e:
            print(colored(f"Failed to save model: {e}", "red"))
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

        checkpoint_dir = make_dir(self._log_dir / "checkpoints" / f"stage_{stage}")

        # Save agent model parameters
        if self._save_agent and agent is not None:
            try:
                agent_path = checkpoint_dir / f"agent_{stage}.pt"
                agent.save(agent_path)
                print(colored(f"Saved agent checkpoint to {agent_path}", "green"))

                # Upload to wandb if enabled
                if self._wandb:
                    artifact = self._wandb.Artifact(
                        f"{self._group}-{self._seed}-checkpoint-{stage}",
                        type="checkpoint",
                    )
                    artifact.add_file(agent_path)
                    # self._wandb.log_artifact(artifact)

            except Exception as e:
                print(colored(f"Failed to save agent checkpoint: {e}", "red"))

        # Save buffer data
        if self._save_buffer and buffer is not None:
            try:
                buffer_path = checkpoint_dir / f"buffer_{stage}.pt"
                buffer.save_buffer(buffer_path, stage)
                print(colored(f"Saved buffer checkpoint to {buffer_path}", "green"))

            except Exception as e:
                print(colored(f"Failed to save buffer checkpoint: {e}", "red"))

        if self._save_buffer and buffer_glob is not None:
            try:
                buffer_glob_path = checkpoint_dir / f"glob_buffer_{stage}.pt"
                buffer_glob.save_buffer(buffer_glob_path, stage)
                print(
                    colored(
                        f"Saved global buffer checkpoint to {buffer_glob_path}", "green"
                    )
                )

            except Exception as e:
                print(colored(f"Failed to save global buffer checkpoint: {e}", "red"))

        print(colored(f"Checkpoint saved for stage {stage}", "blue", attrs=["bold"]))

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
                category: one of 'pretrain', 'train', 'eval', 'glob_train', 'glob_eval'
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
            elif category in {"glob_train", "glob_eval"}:
                _d["step_2"] = d["step"]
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
