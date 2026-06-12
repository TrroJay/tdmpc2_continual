"""MetaWorld v3 environment helpers for CW10 baselines."""

from dataclasses import dataclass
from typing import Dict, List

import gymnasium as gym
import numpy as np

from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE


@dataclass
class EnvSpec:
    task: str
    obs_dim: int
    action_dim: int
    episode_length: int


class MetaWorldV3Wrapper(gym.Wrapper):
    """MetaWorld v3 wrapper with Continual World-compatible step semantics."""

    def __init__(self, env: gym.Env, task: str, episode_length: int, action_repeat: int):
        super().__init__(env)
        self.task = task
        self.episode_length = int(episode_length)
        self.action_repeat = int(action_repeat)
        self._elapsed_steps = 0
        self.camera_name = "corner2"
        if hasattr(self.env, "model"):
            self.env.model.cam_pos[2] = [0.75, 0.075, 0.7]
        if hasattr(self.env, "_freeze_rand_vec"):
            self.env._freeze_rand_vec = False

    def reset(self, **kwargs):
        self._elapsed_steps = 0
        obs, info = self.env.reset(**kwargs)
        return obs.astype(np.float32), info

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info: Dict = {}
        obs = None
        for _ in range(self.action_repeat):
            obs, reward, terminated, truncated, info = self.env.step(action.copy())
            total_reward += float(reward)
            if terminated or truncated:
                break
        self._elapsed_steps += 1
        timeout = self._elapsed_steps >= self.episode_length
        done = bool(terminated or truncated or timeout)
        info = dict(info)
        info["terminated"] = bool(terminated)
        info["TimeLimit.truncated"] = bool(truncated or (timeout and not terminated))
        info["done_to_store"] = bool(terminated and not info["TimeLimit.truncated"])
        info["success"] = float(info.get("success", 0.0))
        return obs.astype(np.float32), total_reward, done, info

    @property
    def max_episode_steps(self) -> int:
        return self.episode_length


def _env_id(task: str) -> str:
    if not task.startswith("mw-"):
        raise ValueError(f"Expected mw-* task name, got {task}")
    return task.split("-", 1)[1] + "-v3-goal-observable"


def make_env(task: str, seed: int, episode_length: int = 200, action_repeat: int = 1) -> gym.Env:
    """Create one MetaWorld v3 goal-observable environment."""
    env_id = _env_id(task)
    if env_id not in ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE:
        raise ValueError(f"Unknown MetaWorld v3 task: {task} -> {env_id}")
    env = ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[env_id](seed=seed, render_mode="rgb_array")
    env = MetaWorldV3Wrapper(env, task, episode_length, action_repeat)
    env.action_space.seed(seed)
    return env


class TaskEnvPool:
    """A small task-indexed environment pool for CL and MTL experiments."""

    def __init__(self, tasks: List[str], seed: int, episode_length: int, action_repeat: int):
        self.tasks = list(tasks)
        self.envs = [
            make_env(task, seed + task_idx, episode_length, action_repeat)
            for task_idx, task in enumerate(self.tasks)
        ]
        first = self.envs[0]
        self.spec = EnvSpec(
            task="CW10",
            obs_dim=int(first.observation_space.shape[0]),
            action_dim=int(first.action_space.shape[0]),
            episode_length=int(first.max_episode_steps),
        )
        self.action_space = first.action_space

    def reset(self, task_idx: int):
        obs, _ = self.envs[task_idx].reset()
        return obs

    def step(self, task_idx: int, action):
        obs, reward, done, info = self.envs[task_idx].step(action)
        return obs, reward, done, info

    def rand_act(self):
        return self.action_space.sample()

    def close(self):
        for env in self.envs:
            env.close()


def append_task_id(obs: np.ndarray, task_idx: int, num_tasks: int, enabled: bool) -> np.ndarray:
    if not enabled:
        return obs.astype(np.float32)
    one_hot = np.zeros(num_tasks, dtype=np.float32)
    one_hot[task_idx] = 1.0
    return np.concatenate([obs.astype(np.float32), one_hot], axis=0)
