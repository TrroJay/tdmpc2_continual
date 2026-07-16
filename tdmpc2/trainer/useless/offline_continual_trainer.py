import os
from copy import deepcopy
from time import time
from pathlib import Path
from glob import glob

import numpy as np
import torch
from tqdm import tqdm
from typing import Union
from tensordict.tensordict import TensorDict

from common.buffer import Buffer
from trainer.base import Trainer

import torch.profiler
from torch.profiler import profile, ProfilerActivity, record_function


class OfflineContinualTrainer(Trainer):
    """
    Trainer class for continual offline TD-MPC2 training. Here we assume tasks are learned sequentially.
    task sequence is specified in cfg.tasks, e.g. tasks=['cw5', 'cw10', 'cw20'].
    """
    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)
        self._start_time = time()
        if self.cfg.with_agent:
            assert os.path.exists(
                self.cfg.agent_path
            ), f"Checkpoint {self.cfg.agent_path} not found! Must be a valid filepath."
            self.agent.load_adapted_net(self.cfg.agent_path)

    def eval(self, task_idx=None):
        """Evaluate a TD-MPC2 agent.

        If `task_idx` is None, evaluate across all tasks in cfg.tasks. If provided, evaluate only that task.
        Returns a dict of metrics keyed by task name (e.g. 'episode_reward+<task>').

        Returns:
            dict:
                {"episode_reward+<task_name>": float, "episode_success+<task_name>": float, ...}
        """
        results = dict()
        if task_idx is None:
            task_range = range(len(self.cfg.tasks))
        else:
            task_range = [task_idx]
        for t_idx in task_range:
            ep_rewards, ep_successes = [], []
            for _ in range(self.cfg.eval_episodes):
                obs, done, ep_reward, ep_success, t = self.env.reset(t_idx), False, 0, 0.0, 0
                while not done:
                    torch.compiler.cudagraph_mark_step_begin()
                    action = self.agent.act(obs, t0=t == 0, eval_mode=True, task=t_idx)
                    obs, reward, done, info = self.env.step(action)
                    ep_reward += reward
                    ep_success = max(ep_success, float(info.get("success", 0.0)))
                    t += 1
                ep_rewards.append(ep_reward)
                ep_successes.append(ep_success)
            results.update(
                {
                    f"episode_reward+{self.cfg.tasks[t_idx]}": np.nanmean(ep_rewards),
                    f"episode_success+{self.cfg.tasks[t_idx]}": np.nanmean(
                        ep_successes
                    ),
                }
            )
        return results

    def _load_single_dataset(
        self, task_name, task_index, track_size=None
    ) -> (TensorDict, dict):

        import re

        # todo: optimize the path search logic
        base_logs = (
            Path.cwd() / "../../../" / "logs"
        )  # find the logs/ directory which saves checkpoints

        # helper: extract numeric stage/buffer id from path for numeric sorting
        def stage_key(p):
            s = str(p)  # convert to string
            # Prioritize processed files: (id, 1) > (id, 0)
            priority = 1 if "processed" in s else 0
            m = re.search(r"stage_([0-9]+)", s)
            if m:
                return int(m.group(1)), priority
            m2 = re.search(r"buffer_([0-9]+).*\.pt", s)
            if m2:
                return int(m2.group(1)), priority
            return 0, priority

        # If a specific track_size is provided, prefer buffer_<track_size>.pt files
        buffer_fps = []  # buffer_file_paths(List[str])
        if track_size is not None:
            specific_pattern = str(
                base_logs
                / task_name
                / "**"
                / "**"
                / "checkpoints"
                / f"stage_{track_size}"
                / f"buffer_{track_size}*.pt"
            )
            buffer_fps = sorted(
                glob(specific_pattern, recursive=True)
            )  # glob for searching for matching files
            if not buffer_fps:
                print(
                    f'No buffer file matching track_size={track_size} for task "{task_name}", falling back to any buffer_*.pt'
                )
        # if no specific files found (or no track_size given), search for any buffer_*.pt
        if not buffer_fps:
            print(f'Searching for any available buffer file for task "{task_name}"...')
            pattern = str(
                base_logs / task_name / "**" / "checkpoints" / "stage_*" / "buffer_*.pt"
            )
            buffer_fps = sorted(glob(pattern, recursive=True))

        target_len = 101
        if buffer_fps:  # found some buffer
            buffer_fps = sorted(buffer_fps, key=stage_key)
            chosen = buffer_fps[-1]

            chosen_path = Path(chosen)
            needs_save = False

            if "processed" in chosen_path.name:
                print(
                    f'Found processed buffer checkpoint for task "{task_name}": {chosen}'
                )
            else:
                # Fallback check: if we picked a raw file, check if a processed sibling exists
                processed_path = chosen_path.with_name(
                    f"{chosen_path.stem}_processed.pt"
                )
                if processed_path.exists():
                    print(
                        f"Found processed buffer checkpoint (via fallback check): {processed_path}"
                    )
                    chosen = str(processed_path)
                else:
                    print(
                        f'Found raw buffer checkpoint for task "{task_name}": {chosen}'
                    )
                    needs_save = True

            td_seq, metadata = process_pt_file(
                chosen, task_index=task_index, target_len=target_len
            )

            if needs_save:
                processed_path = chosen_path.with_name(
                    f"{chosen_path.stem}_processed.pt"
                )
                if not processed_path.exists():
                    print(f"Saving processed buffer to {processed_path}...")
                    # Construct checkpoint dict matching Buffer.save_buffer format
                    checkpoint = {
                        "buffer_data": td_seq,
                        "num_eps": metadata.get("num_eps", td_seq.shape[0]),
                        "capacity": metadata.get("capacity", td_seq.shape[0]),
                        "step": metadata.get("step", 0),
                        "cfg": metadata.get(
                            "cfg",
                            (
                                self.cfg.__dict__
                                if hasattr(self.cfg, "__dict__")
                                else dict(self.cfg)
                            ),
                        ),
                        "storage_device": "cpu",
                    }
                    torch.save(checkpoint, processed_path)
                else:
                    print(
                        f"Processed file {processed_path} already exists, skipping save."
                    )

        return td_seq, metadata

    def _load_dataset(self, task, task_index, track_size=[], concatenate=False):
        """Load dataset for a specific continual task.

        Priority: load saved buffer checkpoint from logs/<task>/.../checkpoints/stage_*/buffer_*.pt
        Fallback: load legacy tensordict .pt files from cfg.data_dir
        """
        # Normalize task name: strip trailing 'v3' if present, ensure 'mw-' prefix
        task_name = task
        if task_name.endswith("v3"):
            task_name = task_name[:-3]
        if not task_name.startswith("mw-"):
            task_name = "mw-" + task_name

        # track_size must be a list of integer

        if concatenate:

            assert isinstance(
                track_size, list
            ), "track_size must be a list of integers or empty."
            td_seqs = []
            E, L = 0, 0
            for index, _track_size in enumerate(track_size):
                _td_seq = self._load_single_dataset(
                    task_name, task_index, track_size=_track_size
                )[0]
                td_seqs.append(_td_seq)
                if index == 0:
                    E += _td_seq.shape[0]
                    L = _td_seq.shape[1]

            if self.cfg.refresh_buffer:
                print("Refreshing buffer as per config...")
                _cfg = deepcopy(self.cfg)
                _cfg.episode_length = L
                _cfg.buffer_size = int(E * L)
                _cfg.steps = _cfg.buffer_size
                self.buffer = Buffer(_cfg)
                for _td_seq in td_seqs:
                    self.buffer.load(_td_seq)
            else:
                if task_index == 0:
                    _cfg = deepcopy(self.cfg)
                    _cfg.episode_length = L
                    if self.cfg.task in {"cw5", "cw10"}:
                        assert self.cfg.task not in {
                            "cw5",
                            "cw10",
                        }, "Rethink buffer size logic for concatenation in cw5/cw10"
                        _cfg.buffer_size = max(_cfg.buffer_size * 10, int(10 * E * L))
                    else:
                        _cfg.buffer_size = max(_cfg.buffer_size, int(E * L))
                    print("Initializing buffer with capacity:", _cfg.buffer_size)
                    # _cfg.steps = max(_cfg.steps, _cfg.buffer_size)
                    self.buffer = Buffer(_cfg)
                else:
                    if getattr(self.buffer.cfg, "episode_length", None) != L:
                        self.buffer.cfg.episode_length = L
                for _td_seq in td_seqs:
                    self.buffer.load(_td_seq)

            return
        else:

            assert (
                isinstance(track_size, int) or track_size is None
            ), "track_size must be an integer or None."

            td_seq, metadata = self._load_single_dataset(
                task_name, task_index, track_size=track_size if track_size else None
            )
            E, L = td_seq.shape[:2]

            if self.cfg.refresh_buffer:
                print("Refreshing buffer as per config...")
                _cfg = deepcopy(self.cfg)
                _cfg.episode_length = L
                _cfg.buffer_size = int(E * L)
                _cfg.steps = _cfg.buffer_size
                self.buffer = Buffer(_cfg)
                self.buffer.load(td_seq)
            else:
                if task_index == 0:
                    _cfg = deepcopy(self.cfg)
                    _cfg.episode_length = L
                    if self.cfg.task in {"cw5", "cw10"}:
                        _cfg.buffer_size = max(_cfg.buffer_size * 10, int(10 * E * L))
                    else:
                        _cfg.buffer_size = max(_cfg.buffer_size, int(E * L))
                    print("Initializing buffer with capacity:", _cfg.buffer_size)
                    _cfg.steps = max(_cfg.steps, _cfg.buffer_size)
                    self.buffer = Buffer(_cfg)
                else:
                    if getattr(self.buffer.cfg, "episode_length", None) != L:
                        self.buffer.cfg.episode_length = L
                self.buffer.load(td_seq)

            print(f"Loaded sequences: episodes={E}, length={L}")
            return

    def _train(self, task, start_step=0):
        """Train a TD-MPC2 agent on a specific task with a global step counter."""

        for i in range(self.cfg.steps):
            # 计算全局步数
            global_iteration = start_step + i

            # Update agent
            train_metrics = self.agent.update(self.buffer)

            # Evaluate agent periodically
            if i == 0:
                continue

            if i % self.cfg.log_freq == 0 or i % self.cfg.eval_freq == 0:

                # 构造一个标准的 metrics 字典
                log_metrics = {
                    "global_iteration": global_iteration,  # 使用全局步数作为 x 轴
                    "iteration": i,  # 任务内部的步数
                    "elapsed_time": time() - self._start_time,
                }
                log_metrics.update(train_metrics)  # combine training metrics

                # 周期性评估时，评估所有已见任务
                if i % self.cfg.eval_freq == 0:
                    eval_m = {"global_iteration": global_iteration}
                    for task_idx in range(self.current_task):
                        eval_m.update(self.eval(task_idx))
                    self.logger.log(eval_m, "cw_eval")

                    # todo: print eval metrics
                    # self.logger.pprint_continual(log_metrics, self.cfg)

                    if i > 0 and (
                        i % self.cfg.save_checkpoint_steps == 0 or i == 500_000
                    ):
                        self.logger.save_agent(
                            self.agent, identifier=f"task{self.current_task}_{i}"
                        )

                # log all data to wandb with category 'cw_train'
                self.logger.log(log_metrics, "cw_train")

        # return number of steps run for this task
        return self.cfg.steps

    def train(self):
        """Train a TD-MPC2 agent."""
        assert self.cfg.multitask and self.cfg.task in {
            "cw5",
            "cw10",
            "cw20",
            "offline-cw-hammer",
            "offline-cw-faucet",
            "offline-cw-push",
        }
        self.task_num = len(
            self.cfg.tasks
        )  # tasks here have been set to names of continual tasks
        self.current_task = 0
        cumulative_steps = 0

        print(
            f"Training agent for {self.task_num} task, {self.cfg.steps} iterations per task..."
        )
        for task in self.cfg.tasks:

            print(
                f"Starting task {self.current_task} ({task}), training for {self.cfg.steps} iterations..."
            )

            self._load_dataset(
                task=task,
                task_index=self.current_task,
                track_size=(
                    self.cfg.concatenate_buffers_size
                    if hasattr(self.cfg, "concatenate_buffers_size")
                    else self.cfg.buffer_size
                ),
                concatenate=(
                    self.cfg.concatenate_buffers
                    if hasattr(self.cfg, "concatenate_buffers")
                    else False
                ),
            )

            self.current_task += 1

            steps_run = self._train(task, start_step=cumulative_steps)
            cumulative_steps += steps_run

            # 任务结束后的最终评估
            final_eval_metrics = {}
            print(f"Evaluating on all {self.current_task} seen tasks...")
            for task_idx in range(self.current_task):
                m = self.eval(task_idx)
                final_eval_metrics.update(m)

            # 为最终评估结果添加全局步数
            final_eval_metrics["step"] = cumulative_steps
            final_eval_metrics["elapsed_time"] = time() - self._start_time

            self.logger.pprint_continual(final_eval_metrics, self.cfg)

            # 使用 'eval' category 来 log 最终评估结果
            # 注意：这里不再需要构造 wandb_final_eval，直接使用 final_eval_metrics 即可
            self.logger.log(final_eval_metrics, "eval")


def _is_seq_tensordict(x) -> bool:
    # 期望 obs/action 等是 [E, L, ...]
    try:
        return isinstance(x, TensorDict) and "obs" in x.keys() and x["obs"].ndim == 3
    except Exception:
        return False


def _is_transitions_tensor_dict(x) -> bool:
    # 期望 obs/action 等是 [N, ...] 且有 episode 字段
    try:
        return (
            isinstance(x, TensorDict)
            and all(
                k in x.keys()
                for k in ("obs", "action", "reward", "terminated", "episode")
            )
            and x["obs"].ndim == 2
        )
    except Exception:
        return False


def _convert_transitions_to_sequences(
    td: TensorDict, target_len: int, task_index: int
) -> TensorDict:
    """将 transition-major 的 TensorDict（含 episode 字段）按轨迹对齐为 [E, L, ...]"""
    obs = td["obs"]  # (N, obs_dim)
    act = td["action"]  # (N, act_dim)
    rew = td["reward"]  # (N,)
    ter = td["terminated"]  # (N,)
    epi = td["episode"].to(torch.long)  # (N,)

    order = torch.argsort(epi, stable=True)  # return the indexes that would sort epi
    epi_sorted = epi[order]
    splits = torch.where(epi_sorted[1:] != epi_sorted[:-1])[0] + 1
    groups = torch.tensor_split(order, splits.tolist())

    kept = []
    for g in groups:
        # 筛选严格等于 target_len 的轨迹，且首行动作为 NaN（作为初始观测行）
        # almost all traj.s in our dataset satisfy this
        if g.numel() != target_len:
            continue
        first_a = act[g[0]]
        if not torch.isnan(first_a).any():
            continue
        kept.append(g)

    if len(kept) == 0:
        raise RuntimeError(
            f"length of kept is 0. Cannot find any trajectory with length={target_len} and first action as NaN."
        )

    E = len(kept)  # number of episodes
    L = target_len  # length of each episode
    obs_dim = obs.shape[1]
    act_dim = act.shape[1]
    dev = obs.device

    obs_out = torch.empty(E, L, obs_dim, dtype=obs.dtype)
    act_out = torch.empty(E, L, act_dim, dtype=act.dtype)
    rew_out = torch.empty(E, L, dtype=rew.dtype)
    ter_out = torch.empty(E, L, dtype=ter.dtype)
    task_out = torch.full((E, L), int(task_index), dtype=torch.long, device=dev)

    for e, g in enumerate(kept):
        obs_out[e] = obs[g]
        act_out[e] = act[g]
        rew_out[e] = rew[g]
        ter_out[e] = ter[g]

    seq_td = TensorDict(
        {
            "obs": obs_out,
            "action": act_out,
            "reward": rew_out,
            "terminated": ter_out,
            "task": task_out,
        },
        batch_size=(E, L),
    )
    return seq_td


def process_pt_file(path: str, task_index: int, target_len: int) -> (TensorDict, dict):
    """
    读取 .pt 文件并规范化为按轨迹对齐的 TensorDict，batch_size=(E, target_len)。
    支持三种输入：
    1) 直接就是序列化 TensorDict（[E, L, ...]）-> 直接返回并补充 task 字段
    2) dict 包装，且 buffer_data 已是序列化 TensorDict -> 取出返回并补充 task 字段
    3) dict 包装，buffer_data 为 transition-major TensorDict（含 episode）-> 转换后返回并补充 task 字段
    """
    obj = torch.load(path, map_location="cpu", weights_only=False)
    metadata = {}

    if _is_seq_tensordict(obj):
        print("is seq tensordict")
        td = obj
        metadata["num_eps"] = td.shape[0]
        metadata["capacity"] = td.shape[0]
    elif isinstance(obj, dict) and "buffer_data" in obj:
        for k in ["num_eps", "capacity", "step", "cfg"]:
            if k in obj:
                metadata[k] = obj[k]

        # our usual case
        inner = obj["buffer_data"]
        if _is_seq_tensordict(inner):
            print("is seq tensordict in dict")
            td = inner
        elif _is_transitions_tensor_dict(inner):
            print("is transitions tensordict in dict")
            td = _convert_transitions_to_sequences(inner, target_len, task_index)
            metadata["num_eps"] = td.shape[0]
        else:
            raise TypeError(f"不支持的 buffer_data 结构：{type(inner)}")
    else:
        raise TypeError(
            f"不支持的 .pt 顶层类型：{type(obj)}（需要 TensorDict 或包含 buffer_data 的 dict）"
        )

    # basic checks
    if not isinstance(td, TensorDict):
        raise TypeError("处理后数据不是 TensorDict")
    if "obs" not in td.keys() or td["obs"].ndim != 3:
        raise ValueError("处理后数据缺少 obs 或维度不是 [E, L, obs_dim]")
    if td.shape[1] != target_len:
        raise AssertionError(
            f"序列时间维为 {td.shape[1]}，与期望的 target_len={target_len} 不一致"
        )

    # add task field if missing
    if "task" not in td.keys() or td["task"].shape != td.shape[:2]:
        E, L = td.shape[:2]
        dev = td["obs"].device
        td.set(
            "task", torch.full((E, L), int(task_index), dtype=torch.long, device=dev)
        )

    return td, metadata
