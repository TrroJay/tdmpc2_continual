"""EWC regularization aligned with the official Continual World implementation."""

from collections import OrderedDict
from typing import Dict, Iterable, Tuple

import torch

try:
    from torch.func import functional_call, jacrev, vmap
except Exception:  # pragma: no cover - depends on the installed PyTorch version.
    functional_call = None
    jacrev = None
    vmap = None

from cw10_baselines.networks import LOG_STD_MAX, LOG_STD_MIN, _select_head


class EWCRegularizer:
    """Diagonal EWC for SAC actor common parameters.

    Official Continual World regularizes common actor parameters by estimating a
    diagonal Fisher from the actor mean/std Jacobians. For multi-head networks,
    task-specific heads are excluded from the penalty.
    """

    def __init__(self, coef: float, fisher_chunk_size: int = 16):
        self.coef = float(coef)
        self.fisher_chunk_size = int(fisher_chunk_size)
        self.old_params: Dict[str, torch.Tensor] = {}
        self.reg_weights: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _regularized_parameters(module: torch.nn.Module) -> Iterable[Tuple[str, torch.nn.Parameter]]:
        multihead = int(getattr(module, "num_heads", 1)) > 1
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            if multihead and not name.startswith("net."):
                continue
            yield name, param

    def penalty(self, module: torch.nn.Module) -> torch.Tensor:
        device = next(module.parameters()).device
        if not self.old_params or not self.reg_weights:
            return torch.tensor(0.0, device=device)
        loss = torch.tensor(0.0, device=device)
        for name, param in self._regularized_parameters(module):
            if name in self.old_params and name in self.reg_weights:
                loss = loss + (self.reg_weights[name] * (param - self.old_params[name]).pow(2)).sum()
        return self.coef * loss

    def estimate(self, agent, replay_buffer, batches: int, batch_size: int):
        if len(replay_buffer) == 0:
            return
        actor = agent.ac.actor
        params = OrderedDict(self._regularized_parameters(actor))
        if not params:
            return

        # Match Regularization_SAC.on_task_start: snapshot current params, then
        # merge newly estimated importance weights into the cumulative weights.
        self.old_params = {name: param.detach().clone() for name, param in params.items()}
        new_weights = {name: torch.zeros_like(param, device=agent.device) for name, param in params.items()}

        actor.train()
        for _ in range(int(batches)):
            batch = replay_buffer.sample_batch(min(int(batch_size), len(replay_buffer)))
            obs = batch["obs"].detach()
            batch_weights = self._importance_weights(actor, params, obs)
            for name in new_weights:
                new_weights[name] += batch_weights[name].detach() / float(batches)

        if self.reg_weights:
            for name, weight in new_weights.items():
                previous = self.reg_weights.get(name, torch.zeros_like(weight)).detach()
                self.reg_weights[name] = previous + weight.detach()
        else:
            self.reg_weights = {name: weight.detach().clone() for name, weight in new_weights.items()}

    def _importance_weights(self, actor, params: OrderedDict, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        if functional_call is not None and jacrev is not None and vmap is not None:
            try:
                return self._importance_weights_func(actor, params, obs)
            except Exception:
                # Fall back to the explicit autograd implementation for older
                # PyTorch/stateless API edge cases.
                pass
        return self._importance_weights_autograd(actor, params, obs)

    def _actor_distribution(self, actor, obs: torch.Tensor, params: OrderedDict = None):
        if params is None:
            net_out = actor.net(actor._core_input(obs))
            mu = _select_head(actor.mu_layer(net_out), obs, actor.num_heads)
            log_std = _select_head(actor.log_std_layer(net_out), obs, actor.num_heads)
        else:
            core_input = actor._core_input(obs)
            net_params = OrderedDict(
                (name[len("net.") :], value) for name, value in params.items() if name.startswith("net.")
            )
            mu_params = OrderedDict(
                (name[len("mu_layer.") :], value)
                for name, value in params.items()
                if name.startswith("mu_layer.")
            )
            log_std_params = OrderedDict(
                (name[len("log_std_layer.") :], value)
                for name, value in params.items()
                if name.startswith("log_std_layer.")
            )
            net_out = functional_call(actor.net, net_params, (core_input,)) if net_params else actor.net(core_input)
            mu_raw = functional_call(actor.mu_layer, mu_params, (net_out,)) if mu_params else actor.mu_layer(net_out)
            log_std_raw = (
                functional_call(actor.log_std_layer, log_std_params, (net_out,))
                if log_std_params
                else actor.log_std_layer(net_out)
            )
            mu = _select_head(mu_raw, obs, actor.num_heads)
            log_std = _select_head(log_std_raw, obs, actor.num_heads)
        log_std = torch.clamp(log_std, LOG_STD_MIN, LOG_STD_MAX)
        mu = actor.action_limit * torch.tanh(mu)
        return mu, torch.exp(log_std)

    def _importance_weights_func(self, actor, params: OrderedDict, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        accum = {name: torch.zeros_like(param, device=obs.device) for name, param in params.items()}
        total = 0
        chunk_size = max(1, self.fisher_chunk_size)

        def stats_for_one(param_dict, obs_one):
            mu, std = self._actor_distribution(actor, obs_one.unsqueeze(0), param_dict)
            return mu.squeeze(0), std.squeeze(0)

        jac_fn = jacrev(stats_for_one, argnums=0, has_aux=False)
        for start in range(0, obs.shape[0], chunk_size):
            obs_chunk = obs[start : start + chunk_size]
            jac_mu, jac_std = vmap(jac_fn, in_dims=(None, 0))(params, obs_chunk)
            with torch.no_grad():
                _, std = self._actor_distribution(actor, obs_chunk)
            for name, param in params.items():
                mu_g = jac_mu[name]
                std_g = jac_std[name]
                broad_std = std.reshape(std.shape + (1,) * param.ndim)
                fisher = (mu_g.pow(2) + 2.0 * std_g.pow(2)) / (broad_std.pow(2) + 1e-6)
                fisher = fisher.sum(dim=1)
                fisher = torch.clamp(fisher, min=1e-5)
                accum[name] += fisher.sum(dim=0)
            total += obs_chunk.shape[0]

        for name in accum:
            accum[name] = (accum[name] / float(max(total, 1))).detach()
        return accum

    def _importance_weights_autograd(self, actor, params: OrderedDict, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        accum = {name: torch.zeros_like(param, device=obs.device) for name, param in params.items()}
        total = 0
        param_names = list(params.keys())
        param_values = list(params.values())

        for obs_one in obs:
            sample_fisher = {name: torch.zeros_like(param, device=obs.device) for name, param in params.items()}
            mu, std = self._actor_distribution(actor, obs_one.unsqueeze(0))
            for action_idx in range(mu.shape[-1]):
                mu_grads = torch.autograd.grad(
                    mu[0, action_idx], param_values, retain_graph=True, allow_unused=True
                )
                std_grads = torch.autograd.grad(
                    std[0, action_idx], param_values, retain_graph=True, allow_unused=True
                )
                denom = std[0, action_idx].pow(2) + 1e-6
                for name, param, mu_g, std_g in zip(param_names, param_values, mu_grads, std_grads):
                    if mu_g is None:
                        mu_g = torch.zeros_like(param)
                    if std_g is None:
                        std_g = torch.zeros_like(param)
                    sample_fisher[name] += (mu_g.pow(2) + 2.0 * std_g.pow(2)) / denom
            for name in accum:
                accum[name] += torch.clamp(sample_fisher[name], min=1e-5).detach()
            total += 1

        for name in accum:
            accum[name] = accum[name] / float(max(total, 1))
        actor.zero_grad(set_to_none=True)
        return accum
