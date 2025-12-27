import torch
from tensordict.tensordict import TensorDict
from torchrl.data.replay_buffers import ReplayBuffer, LazyTensorStorage
from torchrl.data.replay_buffers.samplers import SliceSampler
import argparse
import numpy as np

import concurrent.futures
import queue
import threading
from contextlib import contextmanager


class Buffer:
    """
    Replay buffer for TD-MPC2 training. Based on torchrl.
    Uses CUDA memory if available, and CPU memory otherwise.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self._device = torch.device("cuda:0")
        # self._capacity = min(cfg.buffer_size, cfg.steps)
        self._capacity = cfg.buffer_size
        self._sampler = SliceSampler(
            num_slices=self.cfg.batch_size, 
            # batch_size means number of sequences sampled per batch
            end_key=None,
            traj_key="episode",
            truncated_key=None,
            strict_length=True,
            cache_values=cfg.multitask,
        )
        self._batch_size = cfg.batch_size * (cfg.horizon + 1)
        self._num_eps = 0

    @property
    def capacity(self):
        """Return the capacity of the buffer."""
        return self._capacity

    @property
    def num_eps(self):
        """Return the number of episodes in the buffer."""
        return self._num_eps

    def _reserve_buffer(self, storage):
        """
        Reserve a buffer with the given storage.
        """
        return ReplayBuffer(
            storage=storage,
            sampler=self._sampler,
            pin_memory=True,
            prefetch=8,
            batch_size=self._batch_size, # _batch_size: (horizon+1) x batch_size
        )

    def _init(self, tds):
        """Initialize the replay buffer. Use the first episode to estimate storage requirements."""
        print(f"Buffer capacity: {self._capacity:,}")
        mem_free, _ = torch.cuda.mem_get_info()
        bytes_per_step = sum(
            [
                (
                    v.numel() * v.element_size()
                    if not isinstance(v, TensorDict)
                    else sum([x.numel() * x.element_size() for x in v.values()])
                )
                for v in tds.values()
            ]
        ) / len(tds)
        total_bytes = bytes_per_step * self._capacity
        print(f"Storage required: {total_bytes/1e9:.2f} GB")
        # Heuristic: decide whether to use CUDA or CPU memory
        storage_device = "cuda:0" if 2.5 * total_bytes < mem_free else "cpu"
        print(f"Using {storage_device.upper()} memory for storage.")
        self._storage_device = torch.device(storage_device)
        return self._reserve_buffer(
            LazyTensorStorage(self._capacity, device=self._storage_device)
        )

    def load(self, td):
        """
        Load a batch of episodes into the buffer. This is useful for loading data from disk,
        and is more efficient than adding episodes one by one.
        """
        num_new_eps = len(td)
        episode_idx = torch.arange(
            self._num_eps, self._num_eps + num_new_eps, dtype=torch.int64
        )
        td["episode"] = episode_idx.unsqueeze(-1).expand(-1, td["reward"].shape[1])
        if self._num_eps == 0:
            self._buffer = self._init(td[0])
        td = td.reshape(td.shape[0] * td.shape[1])
        self._buffer.extend(td)
        self._num_eps += num_new_eps
        return self._num_eps

    def add(self, td):
        """Add an episode to the buffer."""
        # create a new tensor 'episode' to index episodes
        # torch.full_like creates a tensor of the same shape as td['reward']
        td["episode"] = torch.full_like(td["reward"], self._num_eps, dtype=torch.int64)
        if self._num_eps == 0:
            self._buffer = self._init(td)
        self._buffer.extend(td)
        self._num_eps += 1
        return self._num_eps

    def _prepare_batch(self, td):
        """
        Prepare a sampled batch for training (post-processing).
        Expects `td` to be a TensorDict with batch size TxB.
        """
        td = td.select(
            "obs", "action", "reward", "terminated", "task", strict=False
        ).to(self._device, non_blocking=True)
        obs = td.get("obs").contiguous()
        action = td.get("action")[1:].contiguous()
        reward = td.get("reward")[1:].unsqueeze(-1).contiguous() 
        terminated = td.get("terminated", None)
        if terminated is not None:
            terminated = td.get("terminated")[1:].unsqueeze(-1).contiguous()
        else:
            terminated = torch.zeros_like(reward)
        task = td.get("task", None)
        if task is not None:
            task = task[0].contiguous()
        return obs, action, reward, terminated, task

    def sample(self):
        """Sample a batch of subsequences from the buffer."""
        # horizon is 3 in cfg, so we sample sequences of length 4
        # sampler: apply division to _batch_size chunks into sequences of length horizon+1
        # permute: rearrange order to (horizon+1) x batch_size
        # todo: transfer long episodes into multiple shorter sequences
        td = self._buffer.sample().view(-1, self.cfg.horizon + 1).permute(1, 0)
        return self._prepare_batch(td)

    # note: save the buffer to disk for continual learning
    def save_buffer(self, filepath, step):
        """
        Save the current buffer state to disk for continual learning.
        Content:
        - checkpoint dict (dict):
                - buffer_data (the actual data storage)
                - num_eps (total number of episodes stored)
                - capacity (buffer capacity)
                - step (training step at which the buffer is saved)
                - cfg (configuration dictionary)
        """
        if hasattr(self, "_buffer"):
            # Create checkpoint dictionary with buffer data and metadata
            cfg_dict = (
                self.cfg.__dict__ if hasattr(self.cfg, "__dict__") else dict(self.cfg)
            )
            checkpoint = {
                "buffer_data": self._buffer._storage._storage,  # The actual data storage
                "num_eps": self._num_eps,  # total num of episodes stored
                "capacity": self._capacity,
                "step": step,
                "cfg": cfg_dict,
                "storage_device": str(self._storage_device),
            }
            # Save to specified filepath
            torch.save(checkpoint, filepath)
            # print(f'Saved buffer checkpoint with {self._num_eps} episodes to {filepath}')
        else:
            print(f"Warning: No buffer data to save at step {step}")

    def load_buffer_checkpoint(self, filepath):
        """Load buffer state from a checkpoint file for continual learning."""
        try:
            checkpoint = torch.load(filepath)
            print(f"Loading buffer checkpoint from {filepath}")

            self.load(checkpoint)

            # Validate checkpoint structure
            required_keys = ["buffer_data", "num_eps", "capacity", "step", "cfg"]
            for key in required_keys:
                if key not in checkpoint:
                    raise ValueError(f'Missing key "{key}" in checkpoint file')

            # Restore buffer state
            self._num_eps = checkpoint["num_eps"]
            self._capacity = checkpoint["capacity"]

            # Initialize buffer if not already done
            if not hasattr(self, "_buffer"):
                # Create a dummy tensordict for initialization
                dummy_td = None
                # we'll initialize after we reconstruct a batched TensorDict below

            # Attempt to reconstruct a batched TensorDict (num_eps x episode_length x ...) and
            # load it through the public Buffer.load() method so the storage is initialized
            # properly via extend(). This avoids relying on torchrl internals.
            data = checkpoint["buffer_data"]
            num_eps = self._num_eps
            loaded = False

        except Exception as e:
            print(f"Failed to load buffer checkpoint from {filepath}: {e}")
            return False
