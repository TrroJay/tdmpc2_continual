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
        if strategy not in {
            "first_n",
            "reservoir",
            "first_last",
            "return_value_stratified",
        }:
            raise ValueError(
                f"Unknown replay_transfer_strategy: {strategy}. "
                "Supported values: first_n, reservoir, first_last, "
                "return_value_stratified."
            )
        return strategy, num_episodes

    def _random_pick_sorted(self, idx, num_select):
        """Randomly pick indices and return them in ascending episode order."""
        num_select = int(num_select)
        if num_select <= 0:
            return idx[:0]
        if idx.numel() <= num_select:
            return idx.sort().values
        pick = torch.randperm(idx.numel(), device=idx.device)[:num_select]
        return idx[pick].sort().values

    def _select_return_value_stratified_episodes(self, td_seq, num_select):
        """
        Select episodes by equal-width return bins over the current task.
        Non-empty bins receive balanced quota, then any leftover quota is filled
        from unselected episodes.
        """
        total_episodes = int(td_seq.shape[0])
        num_select = min(int(num_select), total_episodes)
        if num_select <= 0:
            return td_seq[:0]
        if num_select == total_episodes:
            return td_seq

        num_bins = int(getattr(self.cfg, "replay_return_num_bins", 5))
        if num_bins <= 0:
            raise ValueError(
                f"replay_return_num_bins must be positive, got {num_bins}."
            )

        rewards = torch.nan_to_num(td_seq["reward"], nan=0.0)
        returns = rewards.sum(dim=1).flatten()
        idx_all = torch.arange(total_episodes, device=returns.device)
        min_return = returns.min()
        max_return = returns.max()

        if torch.isclose(min_return, max_return):
            idx = self._random_pick_sorted(idx_all, num_select)
            return td_seq[idx]

        bin_edges = torch.linspace(
            min_return,
            max_return,
            steps=num_bins + 1,
            device=returns.device,
            dtype=returns.dtype,
        )
        bin_ids = torch.bucketize(returns, bin_edges[1:-1], right=False)

        non_empty_bins = []
        for bin_id in range(num_bins):
            bin_idx = idx_all[bin_ids == bin_id]
            if bin_idx.numel() > 0:
                non_empty_bins.append(bin_idx)

        if len(non_empty_bins) == 0:
            idx = self._random_pick_sorted(idx_all, num_select)
            return td_seq[idx]

        base_quota = num_select // len(non_empty_bins)
        remainder = num_select % len(non_empty_bins)
        selected_parts = []
        selected_mask = torch.zeros(
            total_episodes, dtype=torch.bool, device=returns.device
        )

        for i, bin_idx in enumerate(non_empty_bins):
            quota = base_quota + (1 if i < remainder else 0)
            chosen = self._random_pick_sorted(bin_idx, quota)
            if chosen.numel() > 0:
                selected_parts.append(chosen)
                selected_mask[chosen] = True

        num_selected = int(selected_mask.sum().item())
        if num_selected < num_select:
            remaining_idx = idx_all[~selected_mask]
            fill_idx = self._random_pick_sorted(
                remaining_idx, num_select - num_selected
            )
            if fill_idx.numel() > 0:
                selected_parts.append(fill_idx)

        if len(selected_parts) == 0:
            return td_seq[:0]

        idx = torch.cat(selected_parts).unique().sort().values
        if idx.numel() > num_select:
            idx = self._random_pick_sorted(idx, num_select)
        return td_seq[idx]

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

        if strategy == "first_last":
            num_first = int(getattr(self.cfg, "replay_transfer_first_episodes", 400))
            num_last = int(getattr(self.cfg, "replay_transfer_last_episodes", 100))
            if num_first < 0 or num_last < 0:
                raise ValueError(
                    "replay_transfer_first_episodes and "
                    "replay_transfer_last_episodes must be non-negative."
                )
            num_first = min(num_first, total_episodes)
            remaining = max(0, total_episodes - num_first)
            num_last = min(num_last, remaining)
            if num_first + num_last == 0:
                return td_seq[:0]
            if num_last == 0:
                return td_seq[:num_first]
            return torch.cat([td_seq[:num_first], td_seq[-num_last:]], dim=0)

        if strategy == "return_value_stratified":
            return self._select_return_value_stratified_episodes(td_seq, num_select)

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
