"""Replay buffers used by PyTorch SAC CW10 baselines."""

from typing import Dict, Optional

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, obs_dim: int, action_dim: int, size: int, device: torch.device):
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.obs2 = np.zeros((size, obs_dim), dtype=np.float32)
        self.action = np.zeros((size, action_dim), dtype=np.float32)
        self.reward = np.zeros((size, 1), dtype=np.float32)
        self.done = np.zeros((size, 1), dtype=np.float32)
        self.task = np.zeros((size, 1), dtype=np.int64)
        self.size = int(size)
        self.device = device
        self.ptr = 0
        self.current_size = 0
        self.total_seen = 0

    def store(self, obs, action, reward, obs2, done, task_idx: int):
        idx = self._next_index()
        if idx is not None:
            self.obs[idx] = obs
            self.obs2[idx] = obs2
            self.action[idx] = action
            self.reward[idx] = reward
            self.done[idx] = done
            self.task[idx] = task_idx
        self.total_seen += 1

    def _next_index(self) -> Optional[int]:
        idx = self.ptr
        self.ptr = (self.ptr + 1) % self.size
        self.current_size = min(self.current_size + 1, self.size)
        return idx

    def _batch_from_indices(self, idxs) -> Dict[str, torch.Tensor]:
        return {
            "obs": torch.as_tensor(self.obs[idxs], device=self.device),
            "obs2": torch.as_tensor(self.obs2[idxs], device=self.device),
            "action": torch.as_tensor(self.action[idxs], device=self.device),
            "reward": torch.as_tensor(self.reward[idxs], device=self.device),
            "done": torch.as_tensor(self.done[idxs], device=self.device),
            "task": torch.as_tensor(self.task[idxs], device=self.device),
        }

    def sample_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        idxs = np.random.randint(0, self.current_size, size=batch_size)
        return self._batch_from_indices(idxs)

    def __len__(self) -> int:
        return self.current_size


class ReservoirReplayBuffer(ReplayBuffer):
    def _next_index(self) -> Optional[int]:
        if self.current_size < self.size:
            idx = self.current_size
            self.current_size += 1
            return idx
        idx = np.random.randint(0, self.total_seen + 1)
        if idx < self.size:
            return int(idx)
        return None

    def sample_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        batch_size = min(int(batch_size), self.current_size)
        idxs = np.random.choice(self.current_size, size=batch_size, replace=False)
        return self._batch_from_indices(idxs)


def make_replay_buffer(
    buffer_type: str, obs_dim: int, action_dim: int, size: int, device: torch.device
) -> ReplayBuffer:
    if buffer_type == "fifo":
        return ReplayBuffer(obs_dim, action_dim, size, device)
    if buffer_type == "reservoir":
        return ReservoirReplayBuffer(obs_dim, action_dim, size, device)
    raise ValueError(f"Unknown buffer_type={buffer_type}")
