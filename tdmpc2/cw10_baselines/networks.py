"""PyTorch SAC networks for CW10 baselines."""

from typing import Iterable, List

import torch
from torch import nn
import torch.nn.functional as F


LOG_STD_MAX = 2.0
LOG_STD_MIN = -20.0


def _activation(name: str):
    if name == "leaky_relu":
        return nn.LeakyReLU
    if name == "relu":
        return nn.ReLU
    if name == "tanh":
        return nn.Tanh
    raise ValueError(f"Unsupported activation={name}")


class MLPBackbone(nn.Module):
    def __init__(self, input_dim: int, hidden_sizes: Iterable[int], activation: str, use_layer_norm: bool):
        super().__init__()
        hidden_sizes = list(hidden_sizes)
        if not hidden_sizes:
            raise ValueError("hidden_sizes must not be empty")
        layers: List[nn.Module] = [nn.Linear(input_dim, hidden_sizes[0])]
        if use_layer_norm:
            layers += [nn.LayerNorm(hidden_sizes[0]), nn.Tanh()]
        else:
            layers += [_activation(activation)()]
        act = _activation(activation)
        for in_dim, out_dim in zip(hidden_sizes[:-1], hidden_sizes[1:]):
            layers += [nn.Linear(in_dim, out_dim), act()]
        self.net = nn.Sequential(*layers)
        self.output_dim = hidden_sizes[-1]

    def forward(self, x):
        return self.net(x)


def _select_head(out: torch.Tensor, obs: torch.Tensor, num_heads: int) -> torch.Tensor:
    if num_heads == 1:
        return out
    task_one_hot = obs[:, -num_heads:]
    out = out.view(out.shape[0], -1, num_heads)
    return torch.bmm(out, task_one_hot.unsqueeze(-1)).squeeze(-1)


class SquashedGaussianActor(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes,
        action_limit: float,
        num_heads: int = 1,
        hide_task_id: bool = False,
        activation: str = "leaky_relu",
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.num_heads = int(num_heads)
        self.hide_task_id = bool(hide_task_id and self.num_heads > 1)
        core_obs_dim = obs_dim - self.num_heads if self.hide_task_id else obs_dim
        self.net = MLPBackbone(core_obs_dim, hidden_sizes, activation, use_layer_norm)
        self.mu_layer = nn.Linear(self.net.output_dim, action_dim * self.num_heads)
        self.log_std_layer = nn.Linear(self.net.output_dim, action_dim * self.num_heads)
        self.action_limit = float(action_limit)

    def _core_input(self, obs):
        return obs[:, : -self.num_heads] if self.hide_task_id else obs

    def forward(self, obs, deterministic: bool = False, with_logprob: bool = True):
        net_out = self.net(self._core_input(obs))
        mu = _select_head(self.mu_layer(net_out), obs, self.num_heads)
        log_std = _select_head(self.log_std_layer(net_out), obs, self.num_heads)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        std = torch.exp(log_std)
        dist = torch.distributions.Normal(mu, std)
        pi_action = mu if deterministic else dist.rsample()

        logp_pi = None
        if with_logprob:
            logp_pi = dist.log_prob(pi_action).sum(axis=-1)
            logp_pi -= (
                2 * (torch.log(torch.tensor(2.0, device=obs.device)) - pi_action - F.softplus(-2 * pi_action))
            ).sum(axis=1)
        pi_action = torch.tanh(pi_action)
        pi_action = self.action_limit * pi_action
        return pi_action, logp_pi


class QFunction(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes,
        num_heads: int = 1,
        hide_task_id: bool = False,
        activation: str = "leaky_relu",
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.num_heads = int(num_heads)
        self.hide_task_id = bool(hide_task_id and self.num_heads > 1)
        core_obs_dim = obs_dim - self.num_heads if self.hide_task_id else obs_dim
        self.q = MLPBackbone(core_obs_dim + action_dim, hidden_sizes, activation, use_layer_norm)
        self.head = nn.Linear(self.q.output_dim, self.num_heads)

    def _core_input(self, obs, action):
        obs_input = obs[:, : -self.num_heads] if self.hide_task_id else obs
        return torch.cat([obs_input, action], dim=-1)

    def forward(self, obs, action):
        out = self.head(self.q(self._core_input(obs, action)))
        out = _select_head(out, obs, self.num_heads)
        return torch.squeeze(out, -1)


class ActorCritic(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_sizes,
        action_limit: float,
        num_heads: int = 1,
        hide_task_id: bool = False,
        activation: str = "leaky_relu",
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.actor = SquashedGaussianActor(
            obs_dim,
            action_dim,
            hidden_sizes,
            action_limit,
            num_heads=num_heads,
            hide_task_id=hide_task_id,
            activation=activation,
            use_layer_norm=use_layer_norm,
        )
        self.q1 = QFunction(
            obs_dim,
            action_dim,
            hidden_sizes,
            num_heads=num_heads,
            hide_task_id=hide_task_id,
            activation=activation,
            use_layer_norm=use_layer_norm,
        )
        self.q2 = QFunction(
            obs_dim,
            action_dim,
            hidden_sizes,
            num_heads=num_heads,
            hide_task_id=hide_task_id,
            activation=activation,
            use_layer_norm=use_layer_norm,
        )

    def act(self, obs, deterministic: bool = False):
        with torch.no_grad():
            action, _ = self.actor(obs, deterministic=deterministic, with_logprob=False)
            return action.cpu().numpy()
