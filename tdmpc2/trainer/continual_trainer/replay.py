from copy import deepcopy
import gc

import torch

from common.buffer import Buffer
from common import math as td_math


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
            "world_model_score_topk",
        }:
            raise ValueError(
                f"Unknown replay_transfer_strategy: {strategy}. "
                "Supported values: first_n, reservoir, first_last, "
                "return_value_stratified, world_model_score_topk."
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


    def _rank_normalize(self, values):
        """Convert a 1D tensor to percentile ranks in [0, 1]."""
        values = values.flatten()
        n = int(values.numel())
        if n <= 1:
            return torch.zeros_like(values, dtype=torch.float32)
        if torch.isclose(values.min(), values.max()):
            return torch.zeros_like(values, dtype=torch.float32)
        order = torch.argsort(values, stable=True)
        ranks = torch.empty(n, device=values.device, dtype=torch.float32)
        ranks[order] = torch.linspace(0.0, 1.0, n, device=values.device)
        return ranks

    def _q_uncertainty_from_logits(self, q_logits):
        """
        Convert Q ensemble logits to a per-transition disagreement score.
        q_logits shape: [num_q, batch, num_bins].
        """
        uncertainty = (
            str(getattr(self.cfg, "replay_wm_q_uncertainty", "scalar_var"))
            .strip()
            .lower()
        )
        if uncertainty in {"scalar_var", "scalar_variance"}:
            q_values = td_math.two_hot_inv(q_logits.flatten(0, 1), self.cfg).view(
                self.cfg.num_q, -1
            )
            return q_values.var(dim=0, unbiased=False)

        if uncertainty in {"js", "js_divergence"}:
            q_probs = torch.softmax(q_logits, dim=-1)
            q_mean = q_probs.mean(dim=0, keepdim=True)
            eps = 1e-8
            return (
                q_probs
                * (q_probs.clamp_min(eps).log() - q_mean.clamp_min(eps).log())
            ).sum(dim=-1).mean(dim=0)

        raise ValueError(
            "replay_wm_q_uncertainty must be one of "
            "{scalar_var, scalar_variance, js, js_divergence}. "
            f"Got {uncertainty}."
        )

    @torch.no_grad()
    def _world_model_episode_metrics(self, td_seq):
        """
        Score candidate episodes with current world-model errors and Q uncertainty.
        Returns CPU tensors with one scalar per episode.
        """
        if not hasattr(self, "agent") or not hasattr(self.agent, "model"):
            raise RuntimeError(
                "world_model_score_topk requires trainer.agent.model to be available."
            )

        model = self.agent.model
        model.eval()
        device = getattr(self.agent, "device", torch.device("cuda:0"))
        total_episodes = int(td_seq.shape[0])
        chunk_eps = int(getattr(self.cfg, "replay_wm_score_chunk_eps", 128))
        if chunk_eps <= 0:
            raise ValueError(f"replay_wm_score_chunk_eps must be positive, got {chunk_eps}.")

        dyn_parts, rew_parts, q_parts = [], [], []
        for start in range(0, total_episodes, chunk_eps):
            end = min(start + chunk_eps, total_episodes)
            obs = td_seq["obs"][start:end].to(device, non_blocking=True)
            action = td_seq["action"][start:end].to(device, non_blocking=True)
            reward = torch.nan_to_num(
                td_seq["reward"][start:end].to(device, non_blocking=True), nan=0.0
            )
            task = td_seq["task"][start:end].to(device, non_blocking=True).long()

            z = model.encode(obs, task)
            z_curr = z[:, :-1]
            z_next = z[:, 1:]
            action_curr = action[:, 1:]
            reward_curr = reward[:, 1:].reshape(-1, 1)

            e_chunk, l_minus_1, latent_dim = z_curr.shape
            z_curr_flat = z_curr.reshape(-1, latent_dim)
            z_next_flat = z_next.reshape(-1, latent_dim)
            action_flat = action_curr.reshape(-1, action_curr.shape[-1])
            task_flat = task[:, :-1].reshape(-1)

            z_pred = model.next(z_curr_flat, action_flat, task_flat)
            dyn = torch.mean((z_pred - z_next_flat) ** 2, dim=-1).view(
                e_chunk, l_minus_1
            )

            reward_pred = model.reward(z_curr_flat, action_flat, task_flat)
            rew = td_math.soft_ce(reward_pred, reward_curr, self.cfg).view(
                e_chunk, l_minus_1
            )

            q_logits = model.Q(z_curr_flat, action_flat, task_flat, return_type="all")
            q_unc = self._q_uncertainty_from_logits(q_logits).view(e_chunk, l_minus_1)

            dyn_parts.append(dyn.mean(dim=1).detach().cpu())
            rew_parts.append(rew.mean(dim=1).detach().cpu())
            q_parts.append(q_unc.mean(dim=1).detach().cpu())

        return {
            "dynamics_error": torch.cat(dyn_parts),
            "reward_error": torch.cat(rew_parts),
            "q_uncertainty": torch.cat(q_parts),
        }

    def _select_world_model_score_topk_episodes(self, td_seq, num_select):
        """Select top-k episodes by ranked world-model score."""
        total_episodes = int(td_seq.shape[0])
        num_select = min(int(num_select), total_episodes)
        if num_select <= 0:
            return td_seq[:0]
        if num_select == total_episodes:
            return td_seq

        weights = list(getattr(self.cfg, "replay_wm_score_weights", [0.4, 0.2, 0.4]))
        if len(weights) != 3:
            raise ValueError(
                "replay_wm_score_weights must contain [dynamics, reward, q] weights. "
                f"Got {weights}."
            )
        w_dyn, w_rew, w_q = [float(w) for w in weights]

        # 每条轨迹分别计算三项指标的相对排名，再加权，避免原始量纲主导筛选。
        metrics = self._world_model_episode_metrics(td_seq)
        dyn_rank = self._rank_normalize(metrics["dynamics_error"])
        rew_rank = self._rank_normalize(metrics["reward_error"])
        q_rank = self._rank_normalize(metrics["q_uncertainty"])
        score = w_dyn * dyn_rank + w_rew * rew_rank + w_q * q_rank

        # 先按分数选出轨迹，再恢复它们在候选集中的顺序。
        idx = torch.topk(score, k=num_select).indices.sort().values
        returns = torch.nan_to_num(td_seq["reward"], nan=0.0).sum(dim=1).flatten().cpu()
        selected_returns = returns[idx]
        print(
            "World-model top-k replay transfer: "
            f"selected={num_select}/{total_episodes}, "
            f"weights=({w_dyn:.3f},{w_rew:.3f},{w_q:.3f}), "
            f"q_uncertainty={getattr(self.cfg, 'replay_wm_q_uncertainty', 'scalar_var')}, "
            f"return_mean={selected_returns.mean().item():.3f}, "
            f"score_mean={score[idx].mean().item():.3f}, "
            f"dyn_mean={metrics['dynamics_error'][idx].mean().item():.6f}, "
            f"rew_mean={metrics['reward_error'][idx].mean().item():.6f}, "
            f"q_unc_mean={metrics['q_uncertainty'][idx].mean().item():.6f}."
        )

        index_device = td_seq.device if td_seq.device is not None else td_seq["obs"].device
        return td_seq[idx.to(index_device)]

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

        if strategy == "world_model_score_topk":
            return self._select_world_model_score_topk_episodes(td_seq, num_select)

        if num_select == total_episodes:
            return td_seq

        index_device = td_seq.device
        if index_device is None:
            index_device = td_seq["obs"].device
        # reservoir 在任务结束时从候选轨迹中一次性无放回抽样。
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
