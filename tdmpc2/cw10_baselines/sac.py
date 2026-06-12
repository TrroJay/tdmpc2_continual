"""PyTorch SAC agent used by CW10 baseline runners."""

import copy
import math
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F

from cw10_baselines.networks import ActorCritic


class SACAgent:
    def __init__(self, cfg: Dict, obs_dim: int, action_dim: int, action_limit: float, num_tasks: int = 1):
        self.cfg = cfg
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.action_limit = float(action_limit)
        self.num_tasks = int(num_tasks)
        requested = cfg.get("device", "cuda")
        self.device = torch.device(requested if requested == "cpu" or torch.cuda.is_available() else "cpu")
        self.gamma = float(cfg["gamma"])
        self.tau = float(cfg["tau"])
        self.batch_size = int(cfg["batch_size"])
        self.clipnorm = cfg.get("clipnorm", None)
        self.clipnorm = None if self.clipnorm is None else float(self.clipnorm)
        self.multihead = bool(cfg.get("multihead_archs", True)) and self.num_tasks > 1 and cfg.get("use_task_id", True)
        self.num_heads = self.num_tasks if self.multihead else 1
        self.hide_task_id = bool(cfg.get("hide_task_id", True)) and self.multihead
        self.ac = ActorCritic(
            self.obs_dim,
            self.action_dim,
            cfg["hidden_sizes"],
            self.action_limit,
            num_heads=self.num_heads,
            hide_task_id=self.hide_task_id,
            activation=cfg.get("activation", "leaky_relu"),
            use_layer_norm=bool(cfg.get("use_layer_norm", True)),
        ).to(self.device)
        self.ac_targ = copy.deepcopy(self.ac).to(self.device)
        for param in self.ac_targ.parameters():
            param.requires_grad = False
        self._build_optimizers()
        if cfg.get("alpha", "auto") == "auto":
            init = torch.ones((self.num_heads, 1), dtype=torch.float32, device=self.device)
            self.log_alpha = torch.nn.Parameter(init)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=float(cfg["lr"]))
            self.target_entropy = self._target_entropy()
        else:
            self.log_alpha = None
            self.alpha_optimizer = None
            self.target_entropy = None
            self.fixed_alpha = float(cfg["alpha"])
        self.ewc = None
        self.packnet = None
        self.popart = None

    def _build_optimizers(self):
        self.pi_optimizer = torch.optim.Adam(self.ac.actor.parameters(), lr=float(self.cfg["lr"]))
        self.q_optimizer = torch.optim.Adam(
            list(self.ac.q1.parameters()) + list(self.ac.q2.parameters()), lr=float(self.cfg["lr"])
        )

    def reset_optimizers(self):
        self._build_optimizers()
        if self.log_alpha is not None:
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=float(self.cfg["lr"]))

    def reset_critic(self):
        self.ac.q1.apply(self._reset_module)
        self.ac.q2.apply(self._reset_module)
        self.ac_targ.q1.load_state_dict(self.ac.q1.state_dict())
        self.ac_targ.q2.load_state_dict(self.ac.q2.state_dict())
        self._build_optimizers()

    @staticmethod
    def _reset_module(module):
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()

    def _target_entropy(self) -> float:
        if self.cfg.get("target_entropy", "auto") != "auto":
            return float(self.cfg["target_entropy"])
        target_output_std = self.cfg.get("target_output_std", None)
        if target_output_std is None:
            return -float(self.action_dim)
        target_1d_entropy = math.log(float(target_output_std) * math.sqrt(2 * math.pi * math.e))
        return float(self.action_dim) * target_1d_entropy

    def _log_alpha_for_batch(self, obs: torch.Tensor, task: torch.Tensor = None) -> torch.Tensor:
        if self.log_alpha is None:
            return torch.full((obs.shape[0],), math.log(self.fixed_alpha), device=self.device)
        if self.num_heads == 1:
            return self.log_alpha[0, 0].expand(obs.shape[0])
        if self.cfg.get("use_task_id", True) and obs.shape[-1] >= self.num_heads:
            return torch.matmul(obs[:, -self.num_heads :], self.log_alpha).squeeze(-1)
        if task is None:
            raise ValueError("Per-task alpha requires task ids when task one-hot is not in obs")
        return self.log_alpha[task.long().view(-1), 0]

    def alpha_for_batch(self, obs: torch.Tensor, task: torch.Tensor = None) -> torch.Tensor:
        return self._log_alpha_for_batch(obs, task).exp()

    @property
    def alpha(self):
        if self.log_alpha is not None:
            return self.log_alpha.exp().mean()
        return torch.tensor(self.fixed_alpha, device=self.device)

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.ac.act(obs_t, deterministic=deterministic)[0]

    def update(self, replay_buffer) -> Dict[str, float]:
        batch = replay_buffer.sample_batch(self.batch_size)
        obs, obs2 = batch["obs"], batch["obs2"]
        action, reward, done = batch["action"], batch["reward"], batch["done"]
        task = batch.get("task", None)
        if self.popart is not None:
            self.popart.update(reward, task)
            reward = self.popart.normalize(reward, task)

        alpha = self.alpha_for_batch(obs, task)
        alpha_next = self.alpha_for_batch(obs2, task)
        with torch.no_grad():
            action2, logp_action2 = self.ac.actor(obs2)
            q1_pi_targ = self.ac_targ.q1(obs2, action2)
            q2_pi_targ = self.ac_targ.q2(obs2, action2)
            q_pi_targ = torch.min(q1_pi_targ, q2_pi_targ)
            backup = reward.squeeze(-1) + self.gamma * (1 - done.squeeze(-1)) * (
                q_pi_targ - alpha_next.detach() * logp_action2
            )

        q1 = self.ac.q1(obs, action)
        q2 = self.ac.q2(obs, action)
        loss_q = 0.5 * F.mse_loss(q1, backup) + 0.5 * F.mse_loss(q2, backup)
        self.q_optimizer.zero_grad(set_to_none=True)
        loss_q.backward()
        if self.clipnorm is not None:
            torch.nn.utils.clip_grad_norm_(list(self.ac.q1.parameters()) + list(self.ac.q2.parameters()), self.clipnorm)
        self.q_optimizer.step()

        for param in self.ac.q1.parameters():
            param.requires_grad = False
        for param in self.ac.q2.parameters():
            param.requires_grad = False

        pi, logp_pi = self.ac.actor(obs)
        q1_pi = self.ac.q1(obs, pi)
        q2_pi = self.ac.q2(obs, pi)
        q_pi = torch.min(q1_pi, q2_pi)
        loss_pi = (alpha.detach() * logp_pi - q_pi).mean()
        if self.ewc is not None:
            loss_pi = loss_pi + self.ewc.penalty(self.ac.actor)
        self.pi_optimizer.zero_grad(set_to_none=True)
        loss_pi.backward()
        if self.packnet is not None:
            self.packnet.mask_gradients(self.ac.actor)
        if self.clipnorm is not None:
            torch.nn.utils.clip_grad_norm_(self.ac.actor.parameters(), self.clipnorm)
        self.pi_optimizer.step()

        for param in self.ac.q1.parameters():
            param.requires_grad = True
        for param in self.ac.q2.parameters():
            param.requires_grad = True

        alpha_loss = torch.tensor(0.0, device=self.device)
        if self.log_alpha is not None:
            log_alpha = self._log_alpha_for_batch(obs, task)
            alpha_loss = -(log_alpha * (logp_pi.detach() + self.target_entropy)).mean()
            self.alpha_optimizer.zero_grad(set_to_none=True)
            alpha_loss.backward()
            if self.clipnorm is not None:
                torch.nn.utils.clip_grad_norm_([self.log_alpha], self.clipnorm)
            self.alpha_optimizer.step()

        with torch.no_grad():
            for param, param_targ in zip(self.ac.parameters(), self.ac_targ.parameters()):
                param_targ.data.mul_(1 - self.tau)
                param_targ.data.add_(self.tau * param.data)

        return {
            "train/q_loss": float(loss_q.detach().cpu()),
            "train/pi_loss": float(loss_pi.detach().cpu()),
            "train/alpha_loss": float(alpha_loss.detach().cpu()),
            "train/alpha": float(alpha.detach().mean().cpu()),
            "train/q1": float(q1.mean().detach().cpu()),
            "train/q2": float(q2.mean().detach().cpu()),
        }

    def save(self, path):
        torch.save(
            {
                "cfg": self.cfg,
                "ac": self.ac.state_dict(),
                "ac_targ": self.ac_targ.state_dict(),
            },
            path,
        )
