from copy import deepcopy
import gc

import torch

from common.buffer import Buffer


class ContinualReplayMixin:
    def _init_buffer(self):
        print(f"Initializing buffer with capacity: {self.cfg.s_buffer_size}")
        _cfg_single = deepcopy(self.cfg)
        _cfg_single.buffer_size = self.cfg.s_buffer_size
        self.buffer = Buffer(_cfg_single)

        if getattr(self.cfg, "use_glob_buffer", False):
            _cfg_glob = deepcopy(self.cfg)
            _cfg_glob.buffer_size = self.cfg.glob_buffer_size
            print(f"Initializing glob buffer with capacity: {_cfg_glob.buffer_size}")
            self.buffer_glob = Buffer(_cfg_glob)

    def _get_replay_transfer_cfg(self):
        """
        Resolve transfer strategy and episode count for task->global replay transfer.
        Missing fields keep old behavior: first_n + 1000.
        """
        strategy = (
            str(getattr(self.cfg, "replay_transfer_strategy", "first_n"))
            .strip()
            .lower()
        )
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
        return self.buffer_glob.to_episode_sequences(
            target_len=self.cfg.episode_length + 1,
            allow_empty=True,
        )

    def _rebalance_and_reload_global_buffer(self, new_td_seq, task_idx):
        """
        Rebalance global replay by per-task quota and rebuild global buffer.
        """
        target_len = self.cfg.episode_length + 1
        episode_capacity = self.cfg.glob_buffer_size // target_len
        k = int(task_idx) + 1
        quota = episode_capacity // k

        eviction_strategy = getattr(
            self.cfg, "replay_eviction_strategy", "random_within_task"
        )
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
                    pick = torch.randperm(old_idx.numel(), device=old_idx.device)[
                        :quota
                    ]
                    old_idx = old_idx[pick]
                old_idx = old_idx.sort().values
                merged_parts.append(old_td_seq[old_idx])

        if quota > 0 and int(new_td_seq.shape[0]) > quota:
            new_device = (
                new_td_seq.device
                if new_td_seq.device is not None
                else new_td_seq["obs"].device
            )
            pick = torch.randperm(int(new_td_seq.shape[0]), device=new_device)[:quota]
            pick = pick.sort().values
            new_td_seq = new_td_seq[pick]

        if quota > 0 and int(new_td_seq.shape[0]) > 0:
            merged_parts.append(new_td_seq)

        rebuilt_td_seq = None
        for part in merged_parts:
            rebuilt_td_seq = (
                part
                if rebuilt_td_seq is None
                else torch.cat([rebuilt_td_seq, part], dim=0)
            )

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
        if (
            self.cfg.use_glob_buffer
            and hasattr(self, "buffer")
            and self.buffer.num_eps > 0
        ):
            print(f"Moving data from task {task_idx} to glob buffer...")
            try:
                t_idx = task_idx if task_idx is not None else 0
                td_seq = self.buffer.to_episode_sequences(
                    target_len=self.cfg.episode_length + 1,
                    task_index=t_idx,
                    allow_empty=False,
                )

                td_seq = self._select_task_transfer_episodes(td_seq)

                if int(td_seq.shape[0]) == 0:
                    print(
                        "Replay transfer selected 0 episodes; skipping global buffer load."
                    )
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

        if hasattr(self, "buffer"):
            del self.buffer
            gc.collect()
            torch.cuda.empty_cache()

        _cfg_single = deepcopy(self.cfg)
        _cfg_single.buffer_size = self.cfg.s_buffer_size
        self.buffer = Buffer(_cfg_single)
