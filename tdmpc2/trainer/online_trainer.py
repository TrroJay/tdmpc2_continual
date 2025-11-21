from time import time

import numpy as np
import torch
from tensordict.tensordict import TensorDict
from trainer.base import Trainer

from envs import make_env
from tdmpc2 import TDMPC2
import torch.multiprocessing as mp
import queue


class OnlineTrainer(Trainer):
    """Trainer class for single-task online TD-MPC2 training."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._step = 0
        self._ep_idx = 0
        self._start_time = time()

        # Optional: external SAC policy for collection
        # cfg.use_sac_for_collection: bool (default False)
        # cfg.sac_jit_path: optional path to a torch.jit scripted policy
        self._sac_policy = None
        if getattr(self.cfg, "use_sac_for_collection", False):
            jit_path = getattr(self.cfg, "sac_jit_path", None)
            if jit_path is not None:
                try:
                    # load a scripted policy which is expected to accept an observation dict or tensor
                    self._sac_policy = torch.jit.load(jit_path, map_location="cpu")
                except Exception:
                    # fallback to None; user may inject a callable later
                    self._sac_policy = None

            # Optionally support stable-baselines3 SAC models directly (no pt script required)
            sb3_path = getattr(self.cfg, "sac_model_path", None)
            sb3_backend = getattr(self.cfg, "sac_backend", None)
            if (
                self._sac_policy is None
                and sb3_backend == "sb3"
                and sb3_path is not None
            ):
                try:
                    # lazy import to avoid hard dependency unless used
                    import stable_baselines3 as sb3

                    model = sb3.SAC.load(sb3_path, device="cpu")

                    # wrapper to adapt SB3 model.predict to our expected callable signature
                    def _sb3_wrapper(obs_input):
                        # obs_input may be a dict or a tensor with batch dim
                        if isinstance(obs_input, dict):
                            # try to provide the main observation array if common key exists
                            if "obs" in obs_input:
                                np_obs = obs_input["obs"].squeeze(0).cpu().numpy()
                            else:
                                # fallback: convert all tensors to numpy and pass dict
                                np_obs = {
                                    k: v.squeeze(0).cpu().numpy()
                                    for k, v in obs_input.items()
                                }
                        else:
                            np_obs = obs_input.squeeze(0).cpu().numpy()
                        # SB3 predict returns (action, state)
                        action_np, _ = model.predict(np_obs, deterministic=True)
                        # ensure action numpy is 1D for single env; convert to tensor with batch dim
                        act_tensor = torch.from_numpy(action_np).to(
                            dtype=self.env.rand_act().dtype
                        )
                        if act_tensor.dim() == 1:
                            act_tensor = act_tensor.unsqueeze(0)
                        return act_tensor

                    # assign wrapper as callable policy
                    self._sac_policy = _sb3_wrapper
                except Exception:
                    # ignore errors: keep _sac_policy as None so user can inject manually
                    self._sac_policy = None

        # multiprocessing components
        self.num_samplers = self.cfg.num_samplers  # 假设 cfg.num_samplers 已定义
        self.data_queue = None
        self.weights_queues = []
        self.stop_event = None
        self.sampler_processes = []

    def common_metrics(self):
        """Return a dictionary of current metrics."""
        elapsed_time = time() - self._start_time
        return dict(
            step=self._step,
            episode=self._ep_idx,
            elapsed_time=elapsed_time,
            steps_per_second=self._step / elapsed_time,
        )

    def eval(self):
        """Evaluate a TD-MPC2 agent."""
        ep_rewards, ep_successes, ep_lengths = [], [], []
        for i in range(self.cfg.eval_episodes):
            obs, done, ep_reward, t = self.env.reset(), False, 0, 0
            if self.cfg.save_video:
                self.logger.video.init(self.env, enabled=(i == 0))
            while not done:
                torch.compiler.cudagraph_mark_step_begin()
                action = self.agent.act(obs, t0=t == 0, eval_mode=True)
                obs, reward, done, info = self.env.step(action)
                ep_reward += reward
                t += 1
                if self.cfg.save_video:
                    self.logger.video.record(self.env)
            ep_rewards.append(ep_reward)
            ep_successes.append(info["success"])
            ep_lengths.append(t)
            if self.cfg.save_video:
                self.logger.video.save(self._step)
        return dict(
            episode_reward=np.nanmean(ep_rewards),
            episode_success=np.nanmean(ep_successes),
            episode_length=np.nanmean(ep_lengths),
        )

    def to_td(self, obs, action=None, reward=None, terminated=None):
        """Creates a TensorDict for a new episode."""
        if isinstance(obs, dict):
            obs = TensorDict(obs, batch_size=(), device="cpu")
        else:
            obs = obs.unsqueeze(0).cpu()
        if action is None:
            action = torch.full_like(self.env.rand_act(), float("nan"))
        if reward is None:
            reward = torch.tensor(float("nan"))
        if terminated is None:
            terminated = torch.tensor(float("nan"))
        td = TensorDict(
            obs=obs,
            action=action.unsqueeze(0),
            reward=reward.unsqueeze(0),
            terminated=terminated.unsqueeze(0),
            batch_size=(1,),
        )
        return td

    def _sac_act(self, obs):
        """Call the external SAC policy (scripted module or callable) and return an action tensor.

        This helper keeps the shape/dtype consistent with env.rand_act(). It accepts either an
        observation Tensor or a dict and returns a tensor action on CPU.
        """
        # Prepare obs for policy
        obs_input = obs
        if isinstance(obs, TensorDict) or isinstance(obs, dict):
            # convert TensorDict to plain dict of tensors for scripted module if needed
            if isinstance(obs, TensorDict):
                obs_input = {k: v.unsqueeze(0).cpu() for k, v in obs.items()}
            else:
                # assume dict of tensors
                obs_input = {
                    k: v.unsqueeze(0).cpu() if isinstance(v, torch.Tensor) else v
                    for k, v in obs.items()
                }
        else:
            # single tensor observation -> add batch dim
            obs_input = obs.unsqueeze(0).cpu()

        # If a scripted policy is loaded, call it. Otherwise, if user provided an external callable
        # on the trainer object (self._sac_policy), call that. The callable should return an action
        # with batch dimension.
        policy = self._sac_policy
        if policy is None:
            raise RuntimeError("SAC policy not available for collection")

        with torch.no_grad():
            act_out = policy(obs_input)

        # If policy returns a tuple (action, extras), try to pick first element
        if isinstance(act_out, (tuple, list)):
            action = act_out[0]
        else:
            action = act_out

        # Remove batch dim and ensure CPU tensor
        action = action.squeeze(0).cpu()
        # Ensure same dtype/shape as env.rand_act()
        ref = self.env.rand_act()
        if not isinstance(action, torch.Tensor):
            # try converting
            action = torch.tensor(action, dtype=ref.dtype)
        if action.shape != ref.shape:
            # attempt to reshape or repeat/truncate
            try:
                action = action.view_as(ref)
            except Exception:
                # fallback: create zeros and copy as much as possible
                out = torch.zeros_like(ref)
                num = min(out.numel(), action.numel())
                out.view(-1)[:num] = action.view(-1)[:num]
                action = out
        return action

    def train(self):
        """Train a TD-MPC2 agent."""
        train_metrics, done, eval_next = {}, True, False
        while self._step <= self.cfg.steps:
            # Evaluate agent periodically
            if self._step % self.cfg.eval_freq == 0:
                eval_next = True

            # Reset environment
            if done:
                if eval_next:
                    eval_metrics = self.eval()
                    eval_metrics.update(self.common_metrics())
                    self.logger.log(eval_metrics, "eval")
                    eval_next = False

                if self._step > 0:
                    if info["terminated"] and not self.cfg.episodic:
                        raise ValueError(
                            "Termination detected but you are not in episodic mode. "
                            "Set `episodic=true` to enable support for terminations."
                        )
                    train_metrics.update(
                        episode_reward=torch.tensor(
                            [td["reward"] for td in self._tds[1:]]
                        ).sum(),
                        episode_success=info["success"],
                        episode_length=len(self._tds),
                        episode_terminated=info["terminated"],
                    )
                    train_metrics.update(self.common_metrics())
                    self.logger.log(train_metrics, "train")
                    self._ep_idx = self.buffer.add(torch.cat(self._tds))

                obs = self.env.reset()
                self._tds = [self.to_td(obs)]

            # Collect experience
            if self._step > self.cfg.seed_steps:
                # If configured, prefer external SAC policy for collection
                if (
                    getattr(self.cfg, "use_sac_for_collection", False)
                    and self._sac_policy is not None
                ):
                    action = self._sac_act(obs)
                else:
                    action = self.agent.act(obs, t0=len(self._tds) == 1)
            else:
                action = self.env.rand_act()
            obs, reward, done, info = self.env.step(action)
            self._tds.append(self.to_td(obs, action, reward, info["terminated"]))

            # Update agent
            if self._step >= self.cfg.seed_steps:
                if self._step == self.cfg.seed_steps:
                    num_updates = self.cfg.seed_steps
                    print("Pretraining agent on seed data...")
                else:
                    num_updates = 1
                for _ in range(num_updates):
                    _train_metrics = self.agent.update(self.buffer)
                train_metrics.update(_train_metrics)

            if (
                self._step % self.cfg.save_checkpoint_steps == 0 or self._step == 50000
            ) and self._step > 0:
                self.logger.save_checkpoint(
                    stage=self._step, agent=self.agent, buffer=self.buffer
                )

            self._step += 1

        self.logger.finish(self.agent)

