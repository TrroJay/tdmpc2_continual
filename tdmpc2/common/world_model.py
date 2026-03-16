from copy import deepcopy

import torch
import torch.nn as nn

from common import layers, math, init
from tensordict import TensorDict
from tensordict.nn import TensorDictParams


class WorldModel(nn.Module):
    """
    TD-MPC2 implicit world model architecture.
    Can be used for both single-task and multi-task experiments.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.use_task_embedding = cfg.multitask and getattr(
            cfg, "use_task_embedding", True
        )
        effective_task_dim = cfg.task_dim if self.use_task_embedding else 0

        if cfg.multitask:
            self.register_buffer(
                "_action_masks", torch.zeros(len(cfg.tasks), cfg.action_dim)
            )
            for i in range(len(cfg.tasks)):
                print(
                    f"Action mask for task {i} ({cfg.tasks[i]}): first {cfg.action_dims[i]} dims active."
                )
                self._action_masks[i, : cfg.action_dims[i]] = 1.0

        if self.use_task_embedding:
            print("Multi-task world model with task embeddings.")
            self._task_emb = nn.Embedding(len(cfg.tasks), effective_task_dim, max_norm=1)
            print(self._task_emb)
        elif cfg.multitask:
            print("Multi-task world model without task embeddings.")

        self._encoder = layers.enc(cfg)
        self._dynamics = layers.mlp(
            cfg.latent_dim + cfg.action_dim + effective_task_dim,
            2 * [cfg.mlp_dim],
            cfg.latent_dim,
            act=layers.SimNorm(cfg),
        )
        self._reward = layers.mlp(
            cfg.latent_dim + cfg.action_dim + effective_task_dim,
            2 * [cfg.mlp_dim],
            max(cfg.num_bins, 1),
        )
        self._termination = (
            layers.mlp(cfg.latent_dim + effective_task_dim, 2 * [cfg.mlp_dim], 1)
            if cfg.episodic
            else None
        )
        self._pi = layers.mlp(
            cfg.latent_dim + effective_task_dim, 2 * [cfg.mlp_dim], 2 * cfg.action_dim
        )
        self._pi_glob = layers.mlp(
            cfg.latent_dim + effective_task_dim, 2 * [cfg.mlp_dim], 2 * cfg.action_dim
        )
        self._Qs = layers.Ensemble(
            [
                layers.mlp(
                    cfg.latent_dim + cfg.action_dim + effective_task_dim,
                    2 * [cfg.mlp_dim],
                    max(cfg.num_bins, 1),
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_q)
            ]
        )

        self.apply(init.weight_init)
        init.zero_([self._reward[-1].weight, self._Qs.params["2", "weight"]])

        self.register_buffer("log_std_min", torch.tensor(cfg.log_std_min))
        self.register_buffer(
            "log_std_dif", torch.tensor(cfg.log_std_max) - self.log_std_min
        )
        self.init()
        
        self.episode_step = 0
        self.pi_mode = "single"

    def init(self):
        # Create params
        self._detach_Qs_params = TensorDictParams(self._Qs.params.data, no_convert=True)
        self._target_Qs_params = TensorDictParams(
            self._Qs.params.data.clone(), no_convert=True
        )

        # Create modules
        with self._detach_Qs_params.data.to("meta").to_module(self._Qs.module):
            self._detach_Qs = deepcopy(self._Qs)
            self._target_Qs = deepcopy(self._Qs)

        # Assign params to modules
        # We do this strange assignment to avoid having duplicated tensors in the state-dict -- working on a better API for this
        delattr(self._detach_Qs, "params")
        self._detach_Qs.__dict__["params"] = self._detach_Qs_params
        delattr(self._target_Qs, "params")
        self._target_Qs.__dict__["params"] = self._target_Qs_params

    def __repr__(self):
        repr = "TD-MPC2 World Model\n"
        modules = [
            "Encoder",
            "Dynamics",
            "Reward",
            "Termination",
            "Policy prior",
            "Global Policy prior",
            "Q-functions",
        ]
        for i, m in enumerate(
            [
                self._encoder,
                self._dynamics,
                self._reward,
                self._termination,
                self._pi,
                self._pi_glob,
                self._Qs,
            ]
        ):
            if m == self._termination and not self.cfg.episodic:
                continue
            repr += f"{modules[i]}: {m}\n"
        repr += "Learnable parameters: {:,}".format(self.total_params)
        return repr

    @property
    def total_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        self.init()
        return self

    def set_pi_mode(self, mode):
        """
        Set policy prior mode.
        `mode` can be one of [`single`, `glob`]:
                - `single`: use single-task policy prior.
                - `glob`: use global policy prior.
        """
        assert mode in {"single", "glob"}
        self.pi_mode = mode

    def reset_pi_network(self):
        """
        reset_pi network when entering a new task
        """
        if self.pi_mode == "single":
            self._pi.apply(init.weight_init)
            init.zero_([self._pi[-1].weight])
        elif self.pi_mode == "glob":
            self._pi_glob.apply(init.weight_init)
            init.zero_([self._pi_glob[-1].weight])
            
    def reset_q_network(self):
        """
        reset_q network when entering a new task
        """
        self._Qs.apply(init.weight_init)
        init.zero_([self._Qs.params["2", "weight"]])
        self.init()

    def train(self, mode=True):
        """
        Overriding `train` method to keep target Q-networks in eval mode.
        """
        super().train(mode)
        self._target_Qs.train(False)
        return self

    def soft_update_target_Q(self):
        """
        Soft-update target Q-networks using Polyak averaging.
        """
        self._target_Qs_params.lerp_(self._detach_Qs_params, self.cfg.tau)

    def task_emb(self, x, task):
        """
        Continuous task embedding for multi-task experiments.
        Retrieves the task embedding for a given task ID `task`
        and concatenates it to the input `x`.
        """
        # task_embed is concatenated along the last dimension of input x
        if not self.use_task_embedding:
            return x
        if isinstance(task, int):
            task = torch.tensor([task], device=x.device)
        emb = self._task_emb(task.long())  #
        if x.ndim == 3:
            if emb.ndim == 2:
                emb = emb.unsqueeze(0).repeat(x.shape[0], 1, 1)
            elif emb.ndim == 3:
                # If emb is already 3D (e.g. [B, T, D]), we might need to broadcast or repeat
                # But usually task_emb returns [B, D] or [B*T, D] depending on input
                if emb.shape[0] == x.shape[0] and emb.shape[1] == 1:
                    emb = emb.repeat(1, x.shape[1], 1)
                elif emb.shape[0] == 1:
                    emb = emb.repeat(x.shape[0], x.shape[1], 1)
        elif emb.shape[0] == 1:
            emb = emb.repeat(x.shape[0], 1)
        return torch.cat([x, emb], dim=-1)

    def encode(self, obs, task):
        """
        Encodes an observation into its latent representation.
        This implementation assumes a single state-based observation.
        """
        if self.use_task_embedding:
            obs = self.task_emb(obs, task)
        if self.cfg.obs == "rgb" and obs.ndim == 5:
            print("Encoding sequence of rgb images...")
            return torch.stack([self._encoder[self.cfg.obs](o) for o in obs])
        # print("obs shape:", obs.shape)
        return self._encoder[self.cfg.obs](obs)

    def next(self, z, a, task):
        """
        Predicts the next latent state given the current latent state and action.
        """
        if self.use_task_embedding:
            z = self.task_emb(z, task)
        z = torch.cat([z, a], dim=-1)
        # remove stochasticity for deterministic dynamics
        return self._dynamics(z)

    def reward(self, z, a, task):
        """
        Predicts instantaneous (single-step) reward.
        """
        if self.use_task_embedding:
            z = self.task_emb(z, task)
        z = torch.cat([z, a], dim=-1)
        return self._reward(z)

    def termination(self, z, task, unnormalized=False):
        """
        Predicts termination signal.
        """
        assert task is None
        if self.use_task_embedding:
            z = self.task_emb(z, task)
        if unnormalized:
            return self._termination(z)
        return torch.sigmoid(self._termination(z))

    def pi(self, z, task):
        """
        Samples an action from the policy prior.
        The policy prior is a Gaussian distribution with
        mean and (log) std predicted by a neural network.
        """
        if self.use_task_embedding:
            z = self.task_emb(z, task)

        if self.pi_mode == "glob":
            mean, log_std = self._pi_glob(z).chunk(2, dim=-1)
        elif self.pi_mode == "single":
            mean, log_std = self._pi(z).chunk(2, dim=-1)
        log_std = math.log_std(log_std, self.log_std_min, self.log_std_dif)
        eps = torch.randn_like(mean)

        if self.cfg.multitask:  # Mask out unused action dimensions
            mean = mean * self._action_masks[task]
            log_std = log_std * self._action_masks[task]
            eps = eps * self._action_masks[task]
            action_dims = self._action_masks.sum(-1)[task].unsqueeze(-1)
        else:  # No masking
            action_dims = None

        log_prob = math.gaussian_logprob(eps, log_std)

        # Scale log probability by action dimensions
        size = eps.shape[-1] if action_dims is None else action_dims
        scaled_log_prob = log_prob * size

        # Reparameterization trick
        action = mean + eps * log_std.exp()
        mean, action, log_prob = math.squash(mean, action, log_prob)

        entropy_scale = scaled_log_prob / (log_prob + 1e-8)
        info = TensorDict(
            {
                "mean": mean,
                "log_std": log_std,
                "action_prob": 1.0,
                "entropy": -log_prob,
                "scaled_entropy": -log_prob * entropy_scale,
            }
        )
        return action, info

    def Q(self, z, a, task, return_type="min", target=False, detach=False):
        """
        Predict state-action value.
        `return_type` can be one of [`min`, `avg`, `all`]:
                - `min`: return the minimum of two randomly subsampled Q-values.
                - `avg`: return the average of two randomly subsampled Q-values.
                - `all`: return all Q-values.
        `target` specifies whether to use the target Q-networks or not.
        """
        assert return_type in {"min", "avg", "all"}

        if self.use_task_embedding:
            z = self.task_emb(z, task)

        z = torch.cat([z, a], dim=-1)
        if target:
            qnet = self._target_Qs
        elif detach:
            qnet = self._detach_Qs
        else:
            qnet = self._Qs
        out = qnet(z)

        if return_type == "all":
            return out

        qidx = torch.randperm(self.cfg.num_q, device=out.device)[:2]
        Q = math.two_hot_inv(out[qidx], self.cfg) # num_bins -> 1
        if return_type == "min":
            return Q.min(0).values
        return Q.sum(0) / 2

    def step(self, z, action, task):
        """
        Given observation and action, returns next latent state and reward.
        """
        next_z = self.next(z, action, task)
        next_z = next_z.squeeze(0)
        reward = self.reward(z, action, task)
        reward = math.decode_reward(reward, self.cfg)
        reward = reward.squeeze(0)
        info = TensorDict({"terminated": 0})
        self.episode_step += 1
        if self.episode_step == 100:
            self.episode_step = 0
            return next_z, reward, 1, info
        return next_z, reward, 0, info
