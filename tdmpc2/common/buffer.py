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


def transitions_to_sequences(td, target_len, task_index=None, allow_empty=False):
    """Convert transition-major buffer storage into episode-major sequences."""
    obs = td["obs"]
    act = td["action"]
    rew = td["reward"]
    ter = td["terminated"]
    epi = td["episode"].to(torch.long)
    task = td.get("task", None)

    order = torch.argsort(epi, stable=True)
    epi_sorted = epi[order]
    splits = torch.where(epi_sorted[1:] != epi_sorted[:-1])[0] + 1
    groups = torch.tensor_split(order, splits.tolist())

    kept = []
    for g in groups:
        if g.numel() == target_len and torch.isnan(act[g[0]]).any():
            kept.append(g)

    if len(kept) == 0:
        if allow_empty:
            return None
        raise RuntimeError(
            f"Cannot find any trajectory with length={target_len} and first action as NaN."
        )

    E = len(kept)
    L = target_len
    dev = obs.device
    obs_out = torch.empty(E, L, obs.shape[1], dtype=obs.dtype, device=dev)
    act_out = torch.empty(E, L, act.shape[1], dtype=act.dtype, device=dev)
    rew_out = torch.empty(E, L, dtype=rew.dtype, device=dev)
    ter_out = torch.empty(E, L, dtype=ter.dtype, device=dev)
    if task_index is None and task is not None:
        task = task.to(torch.long)
        task_out = torch.empty(E, L, dtype=task.dtype, device=dev)
    else:
        task_out = torch.full(
            (E, L), int(task_index or 0), dtype=torch.long, device=dev
        )

    for e, g in enumerate(kept):
        obs_out[e] = obs[g]
        act_out[e] = act[g]
        rew_out[e] = rew[g]
        ter_out[e] = ter[g]
        if task_index is None and task is not None:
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


def process_buffer_file(path, task_index, target_len):
    """Load a saved buffer file and normalize it to [episodes, length] TensorDict."""

    def is_seq_tensordict(x):
        return isinstance(x, TensorDict) and "obs" in x.keys() and x["obs"].ndim == 3

    def is_transition_tensordict(x):
        return (
            isinstance(x, TensorDict)
            and all(k in x.keys() for k in ("obs", "action", "reward", "terminated", "episode"))
            and x["obs"].ndim == 2
        )

    obj = torch.load(path, map_location="cpu", weights_only=False)
    metadata = {}

    if is_seq_tensordict(obj):
        td = obj
        metadata["num_eps"] = td.shape[0]
        metadata["capacity"] = td.shape[0]
    elif isinstance(obj, dict) and "buffer_data" in obj:
        metadata.update({k: obj[k] for k in ("num_eps", "capacity", "step", "cfg") if k in obj})
        inner = obj["buffer_data"]
        if is_seq_tensordict(inner):
            td = inner
        elif is_transition_tensordict(inner):
            td = transitions_to_sequences(inner, target_len, task_index=task_index)
            metadata["num_eps"] = td.shape[0]
        else:
            raise TypeError(f"Unsupported buffer_data structure: {type(inner)}")
    else:
        raise TypeError(
            f"Unsupported buffer file top-level type: {type(obj)}. "
            "Expected TensorDict or dict with buffer_data."
        )

    if not isinstance(td, TensorDict):
        raise TypeError("Processed buffer data is not a TensorDict.")
    if "obs" not in td.keys() or td["obs"].ndim != 3:
        raise ValueError("Processed buffer data must include obs with shape [E, L, obs_dim].")
    if td.shape[1] != target_len:
        raise AssertionError(
            f"Sequence length {td.shape[1]} does not match target_len={target_len}."
        )

    if "task" not in td.keys() or td["task"].shape != td.shape[:2]:
        E, L = td.shape[:2]
        dev = td["obs"].device
        td.set("task", torch.full((E, L), int(task_index), dtype=torch.long, device=dev))

    return td, metadata


class Buffer:
    """
    Replay buffer for TD-MPC2 training. Based on torchrl.
    Uses CUDA memory if available, and CPU memory otherwise.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self._device = torch.device("cuda:0")
        # self._capacity = min(cfg.buffer_size, cfg.steps)
        self._capacity = self.cfg.buffer_size
        self._sampler = SliceSampler(
            num_slices=self.cfg.batch_size,
            # batch_size means number of sequences sampled per batch
            end_key=None,
            traj_key="episode",
            truncated_key=None,
            strict_length=True,
            cache_values=self.cfg.multitask,
        )
        self._batch_size = self.cfg.batch_size * (self.cfg.horizon + 1)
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
            batch_size=self._batch_size,  # _batch_size: (horizon+1) x batch_size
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
        # Heuristic: decide whether to use CUDA or CPU memory unless explicitly configured.
        buffer_device = str(getattr(self.cfg, "buffer_device", "auto")).strip().lower()
        if buffer_device in {"cpu", "cuda", "cuda:0"}:
            storage_device = "cuda:0" if buffer_device.startswith("cuda") else "cpu"
        elif buffer_device == "auto":
            storage_device = "cuda:0" if 2.5 * total_bytes < mem_free else "cpu"
        else:
            raise ValueError(
                f"Unknown buffer_device={buffer_device}. Expected auto, cpu, or cuda."
            )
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

    def to_episode_sequences(
        self, target_len=None, task_index=None, allow_empty=True
    ):
        """Return stored transitions as episode-major TensorDict sequences."""
        if self._num_eps <= 0 or not hasattr(self, "_buffer"):
            if allow_empty:
                return None
            raise RuntimeError("Cannot export sequences from an empty buffer.")

        target_len = target_len or self.cfg.episode_length + 1
        total_steps = min(self._capacity, self._num_eps * target_len)
        if total_steps <= 0:
            if allow_empty:
                return None
            raise RuntimeError("Cannot export sequences from an empty buffer.")

        storage = self._buffer._storage._storage[:total_steps]
        return transitions_to_sequences(
            storage,
            target_len,
            task_index=task_index,
            allow_empty=allow_empty,
        )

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
