import numpy as np
import gymnasium as gym
from envs.wrappers.timeout import Timeout

# from metaworld.envs import ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE
from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE


class MetaWorldWrapper(gym.Wrapper):
    def __init__(self, env, cfg):
        super().__init__(env)
        self.env = env
        self.cfg = cfg
        self.camera_name = "corner2"
        self.env.model.cam_pos[2] = [0.75, 0.075, 0.7]
        self.env._freeze_rand_vec = False
        self.seed = cfg.seed

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        obs = obs.astype(np.float32)
        self.env.step(np.zeros(self.env.action_space.shape))
        return obs

    def step(self, action):
        reward = 0
        step_success = 0.0
        for _ in range(2):
            obs, r, terminated, truncated, info = self.env.step(action.copy())
            reward += r
            step_success = max(step_success, float(info.get("success", 0.0)))
        obs = obs.astype(np.float32)
        info["success"] = step_success
        return obs, reward, False, info

    @property
    def unwrapped(self):
        return self.env.unwrapped

    def render(self, *args, **kwargs):
        return self.env.render().copy()


def make_env(cfg):
    """
    Make Meta-World environment.
    """
    env_id = cfg.task.split("-", 1)[-1] + "-v3-goal-observable"
    print("env_id:", env_id)
    if env_id not in ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE:
        raise ValueError("Unknown task:", cfg.task)
    assert cfg.obs == "state", "This task only supports state observations."
    env = ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[env_id](
        seed=cfg.seed, render_mode="rgb_array"
    )
    env = MetaWorldWrapper(env, cfg)
    # 100 * 2 = 200 steps actually
    env = Timeout(env, max_episode_steps=100)
    env.action_space.seed(cfg.seed)
    return env
