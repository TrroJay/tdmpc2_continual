"""PopArt-style per-task reward normalization for MTL SAC targets."""

from typing import Optional

import torch


class PopArtRewardNormalizer:
    """Track per-task reward moments and normalize Bellman rewards."""

    def __init__(self, num_tasks: int, beta: float, device: torch.device):
        self.beta = float(beta)
        self.mean = torch.zeros(num_tasks, 1, device=device)
        self.var = torch.ones(num_tasks, 1, device=device)

    @torch.no_grad()
    def update(self, rewards: torch.Tensor, task_ids: torch.Tensor):
        task_ids = task_ids.long().view(-1)
        for task_idx in torch.unique(task_ids):
            idx = task_ids == task_idx
            if idx.any():
                r = rewards[idx]
                mean = r.mean()
                var = r.var(unbiased=False).clamp_min(1e-4)
                self.mean[task_idx] = self.beta * self.mean[task_idx] + (1 - self.beta) * mean
                self.var[task_idx] = self.beta * self.var[task_idx] + (1 - self.beta) * var

    def normalize(self, rewards: torch.Tensor, task_ids: Optional[torch.Tensor]):
        if task_ids is None:
            return rewards
        task_ids = task_ids.long().view(-1)
        mean = self.mean[task_ids]
        std = torch.sqrt(self.var[task_ids]).clamp_min(1e-4)
        return (rewards - mean) / std

