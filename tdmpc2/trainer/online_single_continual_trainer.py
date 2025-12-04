import os
from copy import deepcopy
from time import time
from pathlib import Path
from glob import glob

import numpy as np
import torch
from tqdm import tqdm
from tensordict.tensordict import TensorDict

from common.buffer import Buffer
from trainer.base import Trainer


class OfflineTrainer(Trainer):
    """Trainer class for multi-task offline TD-MPC2 training."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._start_time = time()
        if self.cfg.with_agent:
            assert os.path.exists(
                self.cfg.agent_path
            ), f"Checkpoint {self.cfg.agent_path} not found! Must be a valid filepath."
            self.agent.load_adapted_net(self.cfg.agent_path)

    def eval(self):
        """Evaluate a TD-MPC2 agent."""
        results = dict()
        for task_idx in range(len(self.cfg.tasks)):
            ep_rewards, ep_successes = [], []
            for _ in range(self.cfg.eval_episodes):
                obs, done, ep_reward, t = self.env.reset(task_idx), False, 0, 0
                while not done:
                    torch.compiler.cudagraph_mark_step_begin()
                    action = self.agent.act(
                        obs, t0=t == 0, eval_mode=True, task=task_idx
                    )
                    obs, reward, done, info = self.env.step(action)
                    ep_reward += reward
                    t += 1
                ep_rewards.append(ep_reward)
                ep_successes.append(info["success"])
            results.update(
                {
                    f"episode_reward+{self.cfg.tasks[task_idx]}": np.nanmean(
                        ep_rewards
                    ),
                    f"episode_success+{self.cfg.tasks[task_idx]}": np.nanmean(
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

    def _load_dataset(self):
        """Load dataset for offline training."""

        if self.cfg.task in {"mt30", "mt80"}:

            fp = Path(os.path.join(self.cfg.data_dir, "*.pt"))
            fps = sorted(glob(str(fp)))
            assert len(fps) > 0, f"No data found at {fp}"
            print(f"Found {len(fps)} files in {fp}")
            if len(fps) < (20 if self.cfg.task == "mt80" else 4):
                print(
                    f"WARNING: expected 20 files for mt80 task set, 4 files for mt30 task set, found {len(fps)} files."
                )

            # Create buffer for sampling
            _cfg = deepcopy(self.cfg)
            _cfg.episode_length = 101 if self.cfg.task == "mt80" else 501
            _cfg.buffer_size = 550_450_000 if self.cfg.task == "mt80" else 345_690_000
            _cfg.steps = _cfg.buffer_size
            self.buffer = Buffer(_cfg)
            for fp in tqdm(fps, desc="Loading data"):
                td = torch.load(fp, weights_only=False)
                assert td.shape[1] == _cfg.episode_length, (
                    f"Expected episode length {td.shape[1]} to match config episode length {_cfg.episode_length}, "
                    f"please double-check your config."
                )
                self.buffer.load(td)
            expected_episodes = _cfg.buffer_size // _cfg.episode_length
            if self.buffer.num_eps != expected_episodes:
                print(
                    f"WARNING: buffer has {self.buffer.num_eps} episodes, expected {expected_episodes} episodes for {self.cfg.task} task set."
                )
        else:

            if self.cfg.task == "mt2-hammer-faucet":
                buffer_scale = 2
            elif self.cfg.task == "mt5":
                buffer_scale = 5
            else:
                buffer_scale = 1

            current_task = 0

            for task in self.cfg.tasks:

                print(
                    f"Starting task {current_task} ({task}), training for {self.cfg.steps} iterations..."
                )
                task_index = current_task
                track_size = self.cfg.buffer_size

                # Normalize task name: strip trailing 'v3' if present, ensure 'mw-' prefix
                task_name = task
                if task_name.endswith("v3"):
                    task_name = task_name[:-3]
                if not task_name.startswith("mw-"):
                    task_name = "mw-" + task_name

                td_seq, metadata = self._load_single_dataset(
                    task_name, task_index, track_size=track_size if track_size else None
                )

                E, L = td_seq.shape[:2]

                if task_index == 0:
                    _cfg = deepcopy(self.cfg)
                    _cfg.episode_length = L
                    _cfg.buffer_size = max(
                        _cfg.buffer_size * buffer_scale, int(buffer_scale * E * L)
                    )
                    print("Initializing buffer with capacity:", _cfg.buffer_size)
                    # _cfg.steps = max(_cfg.steps, _cfg.buffer_size)
                    self.buffer = Buffer(_cfg)
                else:
                    if getattr(self.buffer.cfg, "episode_length", None) != L:
                        self.buffer.cfg.episode_length = L
                self.buffer.load(td_seq)

                print(f"Loaded sequences: episodes={E}, length={L}")

                current_task += 1

    def train(self):
        """Train a TD-MPC2 agent."""
        # assert self.cfg.multitask and self.cfg.task in {
        #     "mt30",
        #     "mt80",
        #     "mt5",
        #     "mt2-hammer-faucet",
        #     "mt1-hammer-faucet",
        # }, "Offline training only supports multitask training with mt30 or mt80 task sets."
         train_metrics, done, eval_next = {}, True, False
        while self._step <= self.cfg.steps:
            # Evaluate agent periodically
            if self._step % self.cfg.eval_freq == 0:
                eval_next = True

            # Reset environment
            if done:
                if eval_next:
                    eval_metrics = self.eval()
                    eval_metrics.update(self.common_metrics())
                    self.logger.log(eval_metrics, "eval")
                    eval_next = False

                if self._step > 0:
                    if info["terminated"] and not self.cfg.episodic:
                        raise ValueError(
                            "Termination detected but you are not in episodic mode. "
                            "Set `episodic=true` to enable support for terminations."
                        )
                    train_metrics.update(
                        episode_reward=torch.tensor(
                            [td["reward"] for td in self._tds[1:]]
                        ).sum(),
                        episode_success=info["success"],
                        episode_length=len(self._tds),
                        episode_terminated=info["terminated"],
                    )
                    train_metrics.update(self.common_metrics())
                    self.logger.log(train_metrics, "train")
                    # add tds to replay buffer
                    self._ep_idx = self.buffer.add(torch.cat(self._tds))

                obs = self.env.reset()
                self._tds = [self.to_td(obs)]

            # Collect experience
            if self._step > self.cfg.seed_steps:
                # If configured, prefer external SAC policy for collection
                action = self.agent.act(obs, t0=len(self._tds) == 1)
            else:
                # random collection during seeding
                action = self.env.rand_act()
            obs, reward, done, info = self.env.step(action)
            # create and store step to TensorDict by episode
            self._tds.append(self.to_td(obs, action, reward, info["terminated"]))

            # Update agent
            if self._step >= self.cfg.seed_steps:
                if self._step == self.cfg.seed_steps:
                    num_updates = self.cfg.seed_steps
                    print("Pretraining agent on seed data...")
                else:
                    num_updates = 1
                for _ in range(num_updates):
                    _train_metrics = self.agent.update(self.buffer)
                train_metrics.update(_train_metrics)

            if (
                self._step % self.cfg.save_checkpoint_steps == 0 or self._step == 50000
            ) and self._step > 0:
                self.logger.save_checkpoint(
                    stage=self._step, agent=self.agent, buffer=self.buffer
                )

            self._step += 1

        self.logger.finish(self.agent)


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
