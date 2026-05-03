import os
from copy import deepcopy
from time import time
from pathlib import Path
from glob import glob
import random

import numpy as np
import torch
from tqdm import tqdm
from tensordict.tensordict import TensorDict

from common.buffer import Buffer
from trainer.base import Trainer


class OnlineContinualTrainer(Trainer):
    """Trainer class for multi-task offline TD-MPC2 training."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._step_1 = 0  # single policy all steps
        self._step_2 = 0  # global policy all steps
        self._cl_total_steps = 0  # continual-learning global step for offline eval logs
        self._curr_step = 0
        self._curr_task_idx = 0
        self._ep_idx_1 = 0  # single buffer episode idx
        self._ep_idx_2 = 0  # global buffer episode idx
        self.task_num = len(self.cfg.tasks)
        self._start_time = time()
        self.tasks = self.cfg.tasks
        self._eval_seen_tasks_in_single = False  # when True, eval(mode="single") runs on seen tasks
        self._single_pi_replay_with_glob = False  # when True, single-stage dynamic maintain also updates pi with mixed replay

        self.num_samplers = self.cfg.num_samplers  # 假设 cfg.num_samplers 已定义
        
        self.device = torch.device("cuda:0")

        # todo: change agent to true agent with limited interation nums
        if getattr(self.cfg, "with_agent", False):
            assert os.path.exists(
                self.cfg.agent_path
            ), f"Checkpoint {self.cfg.agent_path} not found! Must be a valid filepath."
            self.agent.load_adapted_net(self.cfg.agent_path)

        replay_transfer_strategy, replay_transfer_num = self._get_replay_transfer_cfg()
        print(
            "Replay transfer config: "
            f"strategy={replay_transfer_strategy}, "
            f"num_episodes={replay_transfer_num}"
        )

        self._init_buffer()

    def common_metrics(self, mode="curr"):
        """Return a dictionary of current metrics."""
        elapsed_time = time() - self._start_time

        step_map = {
            "curr": self._curr_step,
            "single_all": self._step_1,
            "glob_all": self._step_2,
        }

        ep_map = {
            "curr": self._ep_idx_1,
            "single_all": self._ep_idx_1,
            "glob_all": self._ep_idx_2,
        }

        if mode not in step_map:
            raise ValueError(f"Unknown common_metricsmode: {mode}")

        return_step = step_map[mode]
        return_ep_idx = ep_map[mode]

        if mode == "curr":
            return dict(
                step=return_step,
            )
        else:
            return dict(
                step=return_step,
                episode=return_ep_idx,
                elapsed_time=elapsed_time,
                steps_per_second=return_step / elapsed_time,
            )

    def _eval(self, tasks):
        results = dict()
        all_rewards, all_successes = [], []
        seen_task_names = set()

        for t_idx, task_name in enumerate(tasks):
            if len(tasks) == 1:
                t_idx = self._curr_task_idx
            ep_rewards, ep_successes = [], []
            for _ in range(self.cfg.eval_episodes):
                obs, done, ep_reward, t = (
                    self.env.reset(t_idx),
                    False,
                    0,
                    0,
                )
                while not done:
                    torch.compiler.cudagraph_mark_step_begin()
                    action = self.agent.act(
                        obs,
                        t0=t == 0,
                        eval_mode=True,
                        task=t_idx,
                        mode="online",
                    )
                    obs, reward, done, info = self.env.step(action)
                    ep_reward += reward
                    t += 1
                ep_rewards.append(ep_reward)
                ep_successes.append(info.get("success", 0))

            task_reward = np.nanmean(ep_rewards)
            task_success = np.nanmean(ep_successes)
            all_rewards.append(task_reward)
            all_successes.append(task_success)

            # Unique keys avoid collisions in CW20 where task names can repeat.
            results[f"episode_reward_t{t_idx}+{task_name}"] = task_reward
            results[f"episode_success_t{t_idx}+{task_name}"] = task_success

            # Keep first-round task-name keys for W&B comparison with CW10.
            # For repeated tasks in CW20 (second round), log under repeat/* keys.
            is_repeat_round = task_name in self.tasks[:t_idx]
            if task_name not in seen_task_names and not is_repeat_round:
                results[f"episode_reward+{task_name}"] = task_reward
                results[f"episode_success+{task_name}"] = task_success
                seen_task_names.add(task_name)
            else:
                results[f"episode_reward+repeat/{t_idx}/{task_name}"] = task_reward
                results[f"episode_success+repeat/{t_idx}/{task_name}"] = task_success

        if len(tasks) > 1 and len(all_rewards) > 0:
            results.update(
                {
                    "episode_reward_avg": np.nanmean(all_rewards),
                    "episode_success_avg": np.nanmean(all_successes),
                }
            )

        return results


    def eval(self, mode="single"):
        """Evaluate a TD-MPC2 agent."""
        addi_task_num = 1 if self._curr_task_idx == len(self.tasks) - 1 else 2
        curr_idx = min(self._curr_task_idx, len(self.tasks) - 1)

        single_tasks = [self.tasks[curr_idx]]
        if mode == "single" and self._eval_seen_tasks_in_single:
            single_tasks = self.tasks[: curr_idx + 1]
        mode_map = {
            "single": single_tasks,
            "glob": self.tasks[: self._curr_task_idx + addi_task_num],
            "all": self.tasks,
        }

        if mode not in mode_map:
            raise ValueError(f"Unknown eval mode: {mode}")

        return self._eval(mode_map[mode])

    def _record_continual_eval_snapshot(self, eval_metrics, phase, active_env=None):
        """Store eval snapshots for post-hoc continual metrics (AP/FGT/nFWT)."""
        if not hasattr(self.logger, "log_continual_eval_snapshot"):
            return
        if active_env is None:
            active_env = min(self._curr_task_idx, len(self.tasks) - 1)
        self.logger.log_continual_eval_snapshot(
            eval_metrics=eval_metrics,
            x=self._cl_total_steps,
            active_env=active_env,
            phase=phase,
            tasks=self.tasks,
        )

    # todo: test Q\R\S and different nums and different Loss
    def select_best_episodes(
        self, td_seq: TensorDict, num_episodes: int, mode="basic"
    ) -> TensorDict:
        """Select the best episodes based on prediction error."""
        print("Selecting best episodes based on prediction error...")

        obs = td_seq["obs"]
        action = td_seq["action"]
        reward = td_seq["reward"]
        terminated = td_seq["terminated"]
        task = td_seq.get("task", None)

        agent_scores = self.agent.cal_episodes_value(
            obs, action, reward, terminated, task, mode=mode
        )

        old_agent_scores = self.old_agent.cal_episodes_value(
            obs, action, reward, terminated, task, mode=mode
        )

        total_scores = (
            old_agent_scores + agent_scores  # Combine scores from both agents
        )

        # total_scores = agent_scores  # Combine scores from both agents

        if num_episodes > len(total_scores):
            num_episodes = len(total_scores)

        if mode == "slice":
            # Align td_seq with scores (scores are L-1 because of next-step prediction)
            # td_seq: (N, T) -> (N, T-1)
            td_seq = td_seq[:, :-1]

            # Flatten td_seq: (N, T-1) -> (N*(T-1))
            td_seq = td_seq.reshape(-1)

            # Flatten scores: (N, T-1) -> (N*(T-1))
            total_scores = total_scores.reshape(-1)

            print(
                f"Reshaped for selection: td_seq={td_seq.shape}, scores={total_scores.shape}"
            )

        # Select largest errors
        topk = torch.topk(total_scores, k=num_episodes)
        indices = topk.indices

        # print(f"Selected episode indices: {indices.tolist()}")
        return td_seq[indices], indices

    def _load_single_dataset(
        self, task_name, task_index, track_size=None, mode="single"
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

            if mode == "glob" and self.cfg.use_glob_buffer:
                # todo: change the episodes number
                td_seq["task"] = torch.full_like(td_seq["task"], task_index)
                print(f"task {task_name} set to {task_index} for glob buffer.")
                print(f"Using only first {2000} episodes for glob buffer.")
                list_td_seq = []
                selected_num = 1000
                original_td_seq = td_seq[:selected_num]
                td_seq = td_seq[:1000]
                td_seq, indices = self.select_best_episodes(td_seq, num_episodes=250)
                # import matplotlib.pyplot as plt

                # nums = [100, 150, 200, 250, 500, 750]
                # nums = [100 * n for n in nums]
                # fig, axes = plt.subplots(2, 3, figsize=(18, 10))
                # axes = axes.flatten()

                # for index, num in enumerate(nums):
                #     _td_seq = original_td_seq.clone()
                #     # td_seq = td_seq[:250]
                #     # td_seq = self.select_best_episodes(
                #     #     td_seq, num_episodes=self.cfg.selected_episodes_nums[task_index]
                #     # )
                #     td_seq, indices = self.select_best_episodes(
                #         _td_seq, num_episodes=num, mode="slice"
                #     )
                #     current_indices = indices.tolist()
                #     list_td_seq.append(current_indices)

                #     # Calculate counts and ratios for thresholds
                #     thresholds = [50, 100, 250, 500]
                #     print(f"Stats for num_episodes={num}:")
                #     for thresh in thresholds:
                #         count = sum(1 for x in current_indices if x < thresh)
                #         ratio = (
                #             count / len(current_indices)
                #             if len(current_indices) > 0
                #             else 0
                #         )
                #         print(f"  < {thresh}: count={count}, ratio={ratio:.4f}")

                #     print(f"Indices list: {current_indices}")

                #     # Plotting
                #     ax = axes[index]
                #     ax.hist(
                #         current_indices,
                #         bins=range(0, 100 * (selected_num + 1), 100),
                #         alpha=0.7,
                #         color="blue",
                #         edgecolor="black",
                #     )
                #     ax.set_title(f"Num Episodes: {num}")
                #     ax.set_xlabel("Episode Index")
                #     ax.set_ylabel("Frequency")
                #     ax.set_xlim(0, 100 * (selected_num + 1))

                # plt.tight_layout()
                # plot_filename = f"indices_distribution_{task_name}.png"
                # plt.savefig(plot_filename)
                # plt.close()
                # print(f"Saved distribution plot to {plot_filename}")

                # # Calculate intersection of indices across all num_episodes settings
                # if list_td_seq:
                #     common_indices = set(list_td_seq[0])
                #     for indices in list_td_seq[1:]:
                #         common_indices.intersection_update(indices)
                #     print(
                #         f"Common indices across all settings: {sorted(list(common_indices))}"
                #     )
                #     print(f"Number of common indices: {len(common_indices)}")

        return td_seq, metadata

    def _load_dataset(self, mode="single"):  # mode: single or glob
        """Load dataset for offline training."""

        if mode == "single":
            load_tasks_names = self.tasks
            track_size = [self.cfg.buffer_size]
            if self.cfg.task == "mt2-hammer-faucet":
                buffer_scale = 2
            elif self.cfg.task == "mt5":
                buffer_scale = 5
            else:
                buffer_scale = 1
        elif mode == "glob":
            load_tasks_names = self.cfg.glob_buffer_tasks
            track_size = self.cfg.glob_buffer_len
            buffer_scale = 1

        for task_index, task in enumerate(load_tasks_names):

            print(f"Starting loading task {task_index} ({task})")

            # Normalize task name: strip trailing 'v3' if present, ensure 'mw-' prefix
            task_name = task
            if task_name.endswith("v3"):
                task_name = task_name[:-3]
            if not task_name.startswith("mw-"):
                task_name = "mw-" + task_name

            # todo: edit _load_single_dataset
            td_seq, metadata = self._load_single_dataset(
                task_name,
                task_index,
                track_size=(track_size[task_index] if track_size[task_index] else None),
                mode=mode,
            )

            torch.cuda.empty_cache()
            E, L = td_seq.shape[:2]

            if mode == "single":
                if task_index == 0:
                    # _cfg.steps = max(_cfg.steps, _cfg.buffer_size)
                    _cfg = deepcopy(self.cfg)
                    _cfg.episode_length = L
                    _cfg.buffer_size = max(
                        _cfg.buffer_size * buffer_scale, int(buffer_scale * E * L)
                    )
                    print("Initializing buffer with capacity:", _cfg.buffer_size)
                    self.buffer = Buffer(_cfg)
                else:
                    if getattr(self.buffer.cfg, "episode_length", None) != L:
                        self.buffer.cfg.episode_length = L
                self.buffer.load(td_seq)

            elif mode == "glob":
                if task_index == 0:
                    _cfg = deepcopy(self.cfg)
                    _cfg.episode_length = L
                    _cfg.buffer_size = self.cfg.glob_buffer_size
                    print("Initializing buffer with capacity:", _cfg.buffer_size)
                    self.buffer_glob = Buffer(_cfg)
                else:
                    if getattr(self.buffer_glob.cfg, "episode_length", None) != L:
                        self.buffer_glob.cfg.episode_length = L
                self.buffer_glob.load(td_seq)

            print(f"Loaded sequences: episodes={E}, length={L}")

    def _init_buffer(self):
        # init current task buffer
        print(f"Initializing buffer with capacity: {self.cfg.s_buffer_size}")
        _cfg_single = deepcopy(self.cfg)
        _cfg_single.buffer_size = self.cfg.s_buffer_size
        self.buffer = Buffer(_cfg_single)

        # init glob buffer
        if getattr(self.cfg, "use_glob_buffer", False):
            _cfg_glob = deepcopy(self.cfg)
            _cfg_glob.buffer_size = self.cfg.glob_buffer_size
            print(f"Initializing glob buffer with capacity: {_cfg_glob.buffer_size}")
            self.buffer_glob = Buffer(_cfg_glob)

        # init synthetic buffer
        if getattr(self.cfg, "online_virtual_learning", False):
            print(
                f"Initializing synthetic buffer with capacity: {self.cfg.synthetic_buffer_size}"
            )
            _cfg_synthetic = deepcopy(self.cfg)
            _cfg_synthetic.buffer_size = self.cfg.synthetic_buffer_size
            self.buffer_synthetic = Buffer(_cfg_synthetic)

    def _get_replay_transfer_cfg(self):
        """
        Resolve transfer strategy and episode count for task->global replay transfer.
        Missing fields keep old behavior: first_n + 1000.
        """
        strategy = str(
            getattr(self.cfg, "replay_transfer_strategy", "first_n")
        ).strip().lower()
        num_episodes = int(getattr(self.cfg, "replay_transfer_num_episodes", 1_000))
        if num_episodes < 0:
            raise ValueError(
                "replay_transfer_num_episodes must be non-negative, "
                f"got {num_episodes}."
            )
        if strategy not in {"first_n", "reservoir"}:
            raise ValueError(
                f"Unknown replay_transfer_strategy: {strategy}. "
                "Supported values: first_n, reservoir."
            )
        return strategy, num_episodes

    def _select_task_transfer_episodes(self, td_seq):
        """
        Select candidate episodes from current task replay before writing to global replay.
        """
        total_episodes = int(td_seq.shape[0])
        if total_episodes == 0:
            return td_seq

        strategy, requested_num = self._get_replay_transfer_cfg()
        num_select = min(requested_num, total_episodes)

        if strategy == "first_n":
            return td_seq[:num_select]

        if num_select == total_episodes:
            return td_seq

        index_device = td_seq.device
        if index_device is None:
            index_device = td_seq["obs"].device
        idx = torch.randperm(total_episodes, device=index_device)[:num_select]
        idx = idx.sort().values
        return td_seq[idx]

    def _extract_global_sequences(self):
        """
        Extract existing episode-aligned sequences from global replay buffer.
        """
        if not hasattr(self, "buffer_glob") or self.buffer_glob.num_eps <= 0:
            return None

        target_len = self.cfg.episode_length + 1
        total_steps = min(self.buffer_glob.capacity, self.buffer_glob.num_eps * target_len)
        if total_steps <= 0:
            return None

        td = self.buffer_glob._buffer._storage._storage[:total_steps]
        obs = td["obs"]
        act = td["action"]
        rew = td["reward"]
        ter = td["terminated"]
        task = td["task"].to(torch.long)
        epi = td["episode"].to(torch.long)

        order = torch.argsort(epi, stable=True)
        epi_sorted = epi[order]
        splits = torch.where(epi_sorted[1:] != epi_sorted[:-1])[0] + 1
        groups = torch.tensor_split(order, splits.tolist())

        kept = []
        for g in groups:
            if g.numel() != target_len:
                continue
            if not torch.isnan(act[g[0]]).any():
                continue
            kept.append(g)

        if len(kept) == 0:
            return None

        E = len(kept)
        L = target_len
        obs_dim = obs.shape[1]
        act_dim = act.shape[1]
        dev = obs.device

        obs_out = torch.empty(E, L, obs_dim, dtype=obs.dtype, device=dev)
        act_out = torch.empty(E, L, act_dim, dtype=act.dtype, device=dev)
        rew_out = torch.empty(E, L, dtype=rew.dtype, device=dev)
        ter_out = torch.empty(E, L, dtype=ter.dtype, device=dev)
        task_out = torch.empty(E, L, dtype=task.dtype, device=dev)

        for e, g in enumerate(kept):
            obs_out[e] = obs[g]
            act_out[e] = act[g]
            rew_out[e] = rew[g]
            ter_out[e] = ter[g]
            task_out[e] = task[g]

        return TensorDict(
            {
                "obs": obs_out,
                "action": act_out,
                "reward": rew_out,
                "terminated": ter_out,
                "task": task_out,
            },
            batch_size=(E, L),
            device=dev,
        )

    def _rebalance_and_reload_global_buffer(self, new_td_seq, task_idx):
        """
        Rebalance global replay by per-task quota and rebuild global buffer.
        """
        target_len = self.cfg.episode_length + 1
        episode_capacity = self.cfg.glob_buffer_size // target_len
        k = int(task_idx) + 1
        quota = episode_capacity // k

        eviction_strategy = getattr(self.cfg, "replay_eviction_strategy", "random_within_task")
        if eviction_strategy != "random_within_task":
            raise ValueError(
                f"Unsupported replay_eviction_strategy: {eviction_strategy}. "
                "Supported values: random_within_task."
            )

        old_td_seq = self._extract_global_sequences()
        merged_parts = []

        if old_td_seq is not None and int(old_td_seq.shape[0]) > 0 and quota > 0:
            old_task_ids = old_td_seq["task"][:, 0].to(torch.long)
            for old_task in torch.unique(old_task_ids).tolist():
                old_idx = torch.where(old_task_ids == old_task)[0]
                if old_idx.numel() > quota:
                    pick = torch.randperm(old_idx.numel(), device=old_idx.device)[:quota]
                    old_idx = old_idx[pick]
                old_idx = old_idx.sort().values
                merged_parts.append(old_td_seq[old_idx])

        if quota > 0 and int(new_td_seq.shape[0]) > quota:
            new_device = new_td_seq.device if new_td_seq.device is not None else new_td_seq["obs"].device
            pick = torch.randperm(int(new_td_seq.shape[0]), device=new_device)[:quota]
            pick = pick.sort().values
            new_td_seq = new_td_seq[pick]

        if quota > 0 and int(new_td_seq.shape[0]) > 0:
            merged_parts.append(new_td_seq)

        rebuilt_td_seq = None
        for part in merged_parts:
            rebuilt_td_seq = part if rebuilt_td_seq is None else torch.cat([rebuilt_td_seq, part], dim=0)

        _cfg_glob = deepcopy(self.cfg)
        _cfg_glob.buffer_size = self.cfg.glob_buffer_size
        self.buffer_glob = Buffer(_cfg_glob)

        if rebuilt_td_seq is not None and int(rebuilt_td_seq.shape[0]) > 0:
            self.buffer_glob.load(rebuilt_td_seq)
            print(
                f"Rebalanced global buffer loaded {rebuilt_td_seq.shape[0]} episodes "
                f"(quota={quota}, k={k}, capacity={episode_capacity})."
            )
        else:
            print(
                f"Rebalanced global buffer is empty "
                f"(quota={quota}, k={k}, capacity={episode_capacity})."
            )

    def _reset_buffer(self, task_idx=None):
        # move old task data to glob buffer
        if (
            self.cfg.use_glob_buffer
            and hasattr(self, "buffer")
            and self.buffer.num_eps > 0
        ):
            print(f"Moving data from task {task_idx} to glob buffer...")
            try:
                # Retrieve data from current buffer
                # Accessing private members to get storage
                total_steps = self.buffer.num_eps * (self.cfg.episode_length + 1)
                transitions = self.buffer._buffer._storage._storage[:total_steps]

                # Convert to sequences
                t_idx = task_idx if task_idx is not None else 0
                td_seq = _convert_transitions_to_sequences(
                    transitions, self.cfg.episode_length + 1, t_idx
                )

                td_seq = self._select_task_transfer_episodes(td_seq)

                if int(td_seq.shape[0]) == 0:
                    print("Replay transfer selected 0 episodes; skipping global buffer load.")
                else:
                    target_len = self.cfg.episode_length + 1
                    episode_capacity = self.cfg.glob_buffer_size // target_len
                    current_eps = min(int(self.buffer_glob.num_eps), episode_capacity)
                    remaining_eps = max(0, episode_capacity - current_eps)

                    replay_append_if_space = bool(
                        getattr(self.cfg, "replay_append_if_space", True)
                    )
                    replay_balance_when_full = bool(
                        getattr(self.cfg, "replay_balance_when_full", False)
                    )

                    if replay_append_if_space and int(td_seq.shape[0]) <= remaining_eps:
                        self.buffer_glob.load(td_seq)
                        print(
                            f"Appended {td_seq.shape[0]} episodes to global buffer "
                            f"(remaining before append={remaining_eps})."
                        )
                    elif replay_balance_when_full:
                        self._rebalance_and_reload_global_buffer(td_seq, t_idx)
                    else:
                        self.buffer_glob.load(td_seq)
                        print(
                            f"Appended {td_seq.shape[0]} episodes to global buffer without rebalance "
                            f"(remaining before append={remaining_eps})."
                        )
            except Exception as e:
                print(f"Error moving data to glob buffer: {e}")

        # reset current task buffer
        if hasattr(self, "buffer"):
            del self.buffer
            import gc

            gc.collect()
            torch.cuda.empty_cache()

        _cfg_single = deepcopy(self.cfg)
        _cfg_single.buffer_size = self.cfg.s_buffer_size
        self.buffer = Buffer(_cfg_single)

    def _reset_networks(self, mode="single"):
        if mode == "single":
            # self.agent.model.reset_q_network()
            self.agent.model.set_pi_mode("single")
            self.agent.model.reset_pi_network()
            self.agent.reset_pi_optim(mode="single")
        elif mode == "glob":
            self.agent.model.set_pi_mode("glob")
            # self.agent.model.reset_pi_network()
            self.agent.reset_pi_optim(mode="glob")
        elif mode == "all":
            self.agent = self.agent.__class__(self.cfg)

    def to_td(self, obs, action=None, reward=None, terminated=None, task=None):
        """Creates a TensorDict for a new episode."""
        if isinstance(obs, dict):
            obs = TensorDict(obs, batch_size=(), device=self.device)
        else:
            obs = obs.unsqueeze(0).to(self.device, non_blocking=True)

        if action is None:
        # 使用 torch.full 而不是 full_like 配合 cpu 变量，直接在 GPU 上创建
            action = torch.full(self.env.action_space.shape, float("nan"), device=self.device)
        else:
            action = action.to(self.device, non_blocking=True)
            
        if reward is None:
            reward = torch.tensor(float("nan"), device=self.device)
        elif not isinstance(reward, torch.Tensor):
            reward = torch.tensor(reward, dtype=torch.float32, device=self.device)
        else:
            reward = reward.to(self.device, non_blocking=True)
            
        if terminated is None:
            terminated = torch.tensor(float("nan"), device=self.device)
        elif not isinstance(terminated, torch.Tensor):
            terminated = torch.tensor(terminated, dtype=torch.float32, device=self.device)
        else:
            terminated = terminated.to(self.device, non_blocking=True)

        if task is None:
            task = torch.tensor(0, dtype=torch.long, device=self.device)
        elif not isinstance(task, torch.Tensor):
            task = torch.tensor(task, dtype=torch.long, device=self.device)
        else:
            task = task.to(self.device, non_blocking=True)

        td = TensorDict(
            obs=obs,
            action=action.unsqueeze(0),
            reward=reward.unsqueeze(0),
            terminated=terminated.unsqueeze(0),
            task=task.unsqueeze(0),  # 将 task 加入 TensorDict
            batch_size=(1,),
            device=self.device
        )
        return td

    def _train_single(self, task, task_idx):
        """Train a TD-MPC2 agent."""

        (
            train_metrics_single,
            train_metrics_all,
            # dynamic_maintain_metrics,
            done,
            eval_next,
        ) = ({}, {}, True, False)
        while self._curr_step < self.cfg.s_steps:  # the interation steps

            # Evaluate agent periodically
            if (
                self._curr_step % self.cfg.s_eval_freq == 0 and self._curr_step > 0
            ) or (self._curr_step == 0 and getattr(self.cfg, "s_eval_at_first", True)):
                eval_next = True

            # Reset environment
            if done:
                if eval_next:

                    eval_metrics = self.eval(mode="single")
                    eval_metrics.update(self.common_metrics("curr"))

                    self.logger.log(eval_metrics, "eval")
                    self._record_continual_eval_snapshot(eval_metrics, phase="single_eval")
                    eval_next = False

                if self._curr_step > 0:
                    if info["terminated"] and not self.cfg.episodic:
                        raise ValueError(
                            "Termination detected but you are not in episodic mode. "
                            "Set `episodic=true` to enable support for terminations."
                        )
                    train_metrics_single.update(
                        {
                            f"episode_reward+{task}": torch.tensor(
                                [td["reward"] for td in self._tds[1:]]
                            ).sum(),
                            f"episode_success+{task}": info["success"],
                        }
                    )

                    train_metrics_single.update(self.common_metrics(mode="curr"))

                    train_metrics_all.update(
                        {
                            f"episode_reward": torch.tensor(
                                [td["reward"] for td in self._tds[1:]]
                            ).sum(),
                            f"episode_success": info["success"],
                            f"episode_length": len(self._tds),
                            f"episode_terminated": info["terminated"],
                        }
                    )

                    train_metrics_all.update(self.common_metrics(mode="single_all"))

                    self.logger.log(train_metrics_single, "train")
                    self.logger.log(train_metrics_all, "train")

                    self._ep_idx_1 = self.buffer.add(torch.cat(self._tds))

                obs = self.env.reset(task_idx)
                self._tds = [self.to_td(obs, task=task_idx)]

            # Collect experience
            if self._curr_step > self.cfg.seed_steps:
                # If configured, prefer external SAC policy for collection
                action = self.agent.act(
                    obs, t0=len(self._tds) == 1, task=task_idx, mode="online"
                )
            else:
                # random collection during seeding
                action = self.env.rand_act()
            obs, reward, done, info = self.env.step(action)
            # create and store step to TensorDict by episode
            self._tds.append(
                self.to_td(obs, action, reward, info["terminated"], task=task_idx)
            )

            # Update agent
            if self._curr_step >= self.cfg.seed_steps and self._curr_step % getattr(self.cfg, "update_freq", 1) == 0:
                if self._curr_step == self.cfg.seed_steps:
                    num_updates = self.cfg.seed_steps
                    print("Pretraining agent on seed data...")
                else:
                    num_updates = getattr(self.cfg, "update_steps", 1)
                for _ in range(num_updates):
                    if (
                        getattr(self.cfg, "use_dynamic_maintain", False)
                        and task_idx > 0
                    ):
                        update_mode = (
                            "dynamic_maintain_pi_replay"
                            if self._single_pi_replay_with_glob
                            else "dynamic_maintain"
                        )
                        _train_metrics = self.agent.update(
                            self.buffer,
                            self.buffer_glob,
                            mode=update_mode,
                            current_task=task_idx,
                        )
                    else:
                        _train_metrics = self.agent.update(
                            self.buffer,
                            mode="basic",
                            current_task=task_idx,
                        )
                    # if (
                    #     getattr(self.cfg, "use_dynamic_maintain", False)
                    #     and task_idx > 0
                    # ):
                    #     _dynamic_maintain_metrics = self.agent.update(
                    #         self.buffer_glob, mode="dynamic_maintain"
                    #     )
                # todo:
                train_metrics_all.update(_train_metrics)
                
                # if getattr(self.cfg, "use_dynamic_maintain", False) and task_idx > 0:
                #     dynamic_maintain_metrics.update(_dynamic_maintain_metrics)

            # Save checkpoint periodically, Save only when training single policy
            if (
                self._curr_step % self.cfg.save_checkpoint_steps == 0
                and self._step_1 > 0
            ):

                if self._curr_step == 0:
                    self.logger.save_checkpoint(
                        stage=self._step_1,
                        agent=self.agent,
                        buffer=self.buffer,
                        buffer_glob=(
                            self.buffer_glob if hasattr(self, "buffer_glob") else None
                        ),
                    )
                else:
                    self.logger.save_checkpoint(
                        stage=self._step_1, agent=self.agent, buffer=self.buffer
                    )

            self._step_1 += 1
            self._curr_step += 1
            self._cl_total_steps += 1

    def _train_global(self, curr_task_idx):

        train_metrics, done, eval_next = {}, True, False
        epi_task_idx = random.randint(0, curr_task_idx)

        while self._curr_step < self.cfg.glob_steps:  # the interation steps

            # Evaluate agent periodically

            if self._curr_step % self.cfg.glob_eval_freq == 0 or self._curr_step == 1:
                eval_metrics = self.eval(mode="glob")
                eval_metrics.update(self.common_metrics(mode="glob_all"))

                self.logger.log(eval_metrics, "glob_eval")
                self._record_continual_eval_snapshot(eval_metrics, phase="glob_eval")

            if self._curr_step % self.cfg.virtual_sample_freq == 0 or self._curr_step < self.cfg.seed_steps:
                # Reset environment
                if done:

                    if self._curr_step > 0:
                        if info["terminated"] and not self.cfg.episodic:
                            raise ValueError(
                                "Termination detected but you are not in episodic mode. "
                                "Set `episodic=true` to enable support for terminations."
                            )
                        train_metrics.update(
                            {
                                f"episode_reward+{self.tasks[epi_task_idx]}": torch.tensor(
                                    [td["reward"] for td in self._tds[1:]]
                                ).sum()
                            },
                            # episode_success=info["success"],
                            episode_length=len(self._tds),
                            episode_terminated=info["terminated"],
                        )
                        train_metrics.update(self.common_metrics(mode="glob_all"))
                        self.logger.log(train_metrics, "glob_train")
                        # if self.cfg.use_dynamic_maintain:
                        #     dynamic_maintain_metrics.update(self.common_metrics())
                        #     self.logger.log(dynamic_maintain_metrics, "dynamic_maintain")

                        # add tds to replay buffer
                        self._ep_idx_2 = self.buffer_synthetic.add(torch.cat(self._tds))

                    obs = self.env.reset(epi_task_idx)
                    z = self.agent.init_state(obs, task=epi_task_idx)
                    self._tds = [self.to_td(z, task=epi_task_idx)]

                    # todo: upgrade done logic
                    # update tasks periodically
                    # epi_task_idx += 1
                    # if epi_task_idx == self._curr_task_idx + 1:
                    #     epi_task_idx = 0
                    epi_task_idx = random.randint(0, curr_task_idx)

                action = self.agent.act(
                    z, t0=len(self._tds) == 1, task=epi_task_idx, mode="virtual"
                )
                action = action.squeeze(0)
                z, reward, done, info = self.agent.step(z, action, task=epi_task_idx)

                # create and store step to TensorDict by episode
                # print("shape ",self.to_td(z, action, reward, info["terminated"], task=epi_task_idx))
                self._tds.append(
                    self.to_td(z, action, reward, info["terminated"], task=epi_task_idx)
                )

            # Pretrain agent with global buffer
            if self._curr_step == 0:
                print("Pretraining agent on global buffer data...")
                for _ in range(self.cfg.seed_steps):
                    _train_metrics = self.agent.virtual_update(self.buffer_glob)
                train_metrics.update(_train_metrics)

            # todo: change to normal
            if self._curr_step >= self.cfg.seed_steps:
                if self._curr_step == self.cfg.seed_steps:
                    num_updates = self.cfg.seed_steps
                    print("Pretraining agent on seed data...")
                else:
                    num_updates = 1
                for _ in range(num_updates):
                    _train_metrics = self.agent.virtual_update(
                        self.buffer_glob, self.buffer_synthetic
                    )

                train_metrics.update(_train_metrics)

            self._step_2 += 1
            self._curr_step += 1
            self._cl_total_steps += 1

    def train_complete(self):

        # tasks here have been set to names of continual tasks

        for task in self.tasks:

            print(
                f"Starting task {self._curr_task_idx} ({task}), training for {self.cfg.s_steps} iterations..."
            )

            if self._curr_task_idx > 0:
                self._reset_networks("single")

            self._curr_step = 0
            self._train_single(task, self._curr_task_idx)

            self._reset_networks("glob")  # change to glob mode

            self._reset_buffer(self._curr_task_idx)

            self._curr_step = 0
            self._train_global(self._curr_task_idx)

            # todo: reset synthetic buffer

            self._curr_task_idx += 1

            # self.logger.log(final_eval_metrics, "eval")

        final_eval_metrics = self.eval(mode="all")
        final_eval_metrics.update(self.common_metrics(mode="glob_all"))
        self.logger.log(final_eval_metrics, "glob_eval")
        self._record_continual_eval_snapshot(
            final_eval_metrics,
            phase="final_all_eval",
            active_env=len(self.tasks) - 1,
        )

        self.logger.finish(self.agent)

    def train_reset_per_task(self):

        for task in self.tasks:

            print(
                f"Starting task {self._curr_task_idx} ({task}), training for {self.cfg.s_steps} iterations..."
            )

            if self._curr_task_idx > 0:
                self._reset_networks("all")
                self._init_buffer()

            self._curr_step = 0
            self._train_single(task, self._curr_task_idx)

            self._curr_task_idx += 1

        final_eval_metrics = self.eval(mode="all")
        final_eval_metrics.update(self.common_metrics("single_all"))
        self.logger.log(final_eval_metrics, "eval")
        self._record_continual_eval_snapshot(
            final_eval_metrics,
            phase="final_all_eval",
            active_env=len(self.tasks) - 1,
        )

        self.logger.finish(self.agent)



    def train_single_no_global(self, pi_replay_with_glob=False):
        """
        Continual learning with a single policy network only.
        - Do not reset policy network when switching tasks.
        - Skip global policy integration stage entirely.
        """
        # Ensure online/single policy branch is active for the whole run.
        self.agent.model.set_pi_mode("single")
        self.agent.optim_mode = "single"

        prev_eval_scope = self._eval_seen_tasks_in_single
        prev_use_dynamic_maintain = getattr(self.cfg, "use_dynamic_maintain", False)
        prev_single_pi_replay = self._single_pi_replay_with_glob

        if pi_replay_with_glob:
            if not getattr(self.cfg, "use_glob_buffer", False):
                raise ValueError(
                    "single_no_global_pi_replay requires `use_glob_buffer=true`."
                )
            # Ensure replay path is active for this experiment even if config forgot to set it.
            self.cfg.use_dynamic_maintain = True
            self._single_pi_replay_with_glob = True

        self._eval_seen_tasks_in_single = True
        try:
            for task in self.tasks:
                print(
                    f"Starting task {self._curr_task_idx} ({task}), training for {self.cfg.s_steps} iterations..."
                )

                self._curr_step = 0
                self._train_single(task, self._curr_task_idx)

                # Keep replay behavior aligned with continual setting while skipping global-policy training.
                if self._curr_task_idx < len(self.tasks) - 1:
                    self._reset_buffer(self._curr_task_idx)

                self._curr_task_idx += 1

            final_eval_metrics = self.eval(mode="all")
            final_eval_metrics.update(self.common_metrics("single_all"))
            self.logger.log(final_eval_metrics, "eval")
            self._record_continual_eval_snapshot(
                final_eval_metrics,
                phase="final_all_eval",
                active_env=len(self.tasks) - 1,
            )

            self.logger.finish(self.agent)
        finally:
            self._eval_seen_tasks_in_single = prev_eval_scope
            self.cfg.use_dynamic_maintain = prev_use_dynamic_maintain
            self._single_pi_replay_with_glob = prev_single_pi_replay

    def train(self):
        """Train a TD-MPC2 agent."""
        assert self.cfg.multitask and self.cfg.task in {
            "CW5",
            "CW10",
            "CW20",
        }
        self.curr_exp = getattr(self.cfg, "continual_learning_exp", "complete")
        print(f"Starting continual training experiment: {self.curr_exp}")
        if self.curr_exp == "complete":
            self.train_complete()
        elif self.curr_exp == "reset_per_task":
            self.train_reset_per_task()
        elif self.curr_exp in {
            "single_no_global",
            "single_policy_no_global",
            "no_global",
        }:
            self.train_single_no_global()
        elif self.curr_exp in {
            "single_no_global_pi_replay",
            "single_policy_no_global_pi_replay",
            "no_global_pi_replay",
        }:
            self.train_single_no_global(pi_replay_with_glob=True)
        else:
            raise ValueError(
                f"Unknown continual_learning_exp: {self.curr_exp}. "
                "Supported values: complete, reset_per_task, "
                "single_no_global, single_no_global_pi_replay."
            )

        print("Continual training completed.")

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
    """将 transition-major 的 TensorDict（含 episode 字段）按轨迹对齐为 [E, L, ...]
    returns:
        TensorDict(
        {
            "obs": obs_out,
            "action": act_out,
            "reward": rew_out,
            "terminated": ter_out,
            "task": task_out,
        },
        batch_size=(E, L),
    )
    """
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
