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

        self.task_emb_mode = getattr(cfg, "task_emb_mode", "legacy_shared")
        self.use_task_embedding = (
            cfg.multitask
            and getattr(cfg, "use_task_embedding", True)
            and self.task_emb_mode != "none"
        )

        self.encoder_task_dim = int(
            getattr(cfg, "encoder_task_dim", cfg.task_dim if self.use_task_embedding else 0)
        )
        self.dynamics_task_dim = int(
            getattr(cfg, "dynamics_task_dim", cfg.task_dim if self.use_task_embedding else 0)
        )
        self.head_task_dim = int(
            getattr(cfg, "head_task_dim", cfg.task_dim if self.use_task_embedding else 0)
        )

        effective_dynamics_task_dim = self.dynamics_task_dim if self.use_task_embedding else 0
        effective_head_task_dim = self.head_task_dim if self.use_task_embedding else 0

        if cfg.multitask:
            self.register_buffer(
                "_action_masks", torch.zeros(len(cfg.tasks), cfg.action_dim)
            )
            for i in range(len(cfg.tasks)):
                print(
                    f"Action mask for task {i} ({cfg.tasks[i]}): first {cfg.action_dims[i]} dims active."
                )
                self._action_masks[i, : cfg.action_dims[i]] = 1.0

        # Task embeddings
        self._task_emb = None
        self._task_emb_model = None
        self._task_emb_head = None

        if self.use_task_embedding:
            if self.task_emb_mode == "legacy_shared":
                assert (
                    self.encoder_task_dim
                    == self.dynamics_task_dim
                    == self.head_task_dim
                ), (
                    "legacy_shared expects encoder/dynamics/head task dims to be identical, "
                    f"got {self.encoder_task_dim}/{self.dynamics_task_dim}/{self.head_task_dim}."
                )
                print("Multi-task world model with legacy shared task embedding.")
                self._task_emb = nn.Embedding(
                    len(cfg.tasks), self.head_task_dim, max_norm=1
                )
                print(self._task_emb)
            elif self.task_emb_mode in {"split_model_head", "split_dyn_head_noenc"}:
                print(
                    f"Multi-task world model with split task embeddings (mode={self.task_emb_mode})."
                )
                if self.dynamics_task_dim > 0:
                    self._task_emb_model = nn.Embedding(
                        len(cfg.tasks), self.dynamics_task_dim, max_norm=1
                    )
                    print("Model-task embedding:", self._task_emb_model)
                if self.head_task_dim > 0:
                    self._task_emb_head = nn.Embedding(
                        len(cfg.tasks), self.head_task_dim, max_norm=1
                    )
                    print("Head-task embedding:", self._task_emb_head)
            else:
                raise ValueError(
                    f"Unknown task_emb_mode: {self.task_emb_mode}. "
                    "Supported values: none, legacy_shared, split_model_head, split_dyn_head_noenc."
                )
        elif cfg.multitask:
            print("Multi-task world model without task embeddings.")

        self._encoder = layers.enc(cfg)
        self._dynamics = layers.mlp(
            cfg.latent_dim + cfg.action_dim + effective_dynamics_task_dim,
            2 * [cfg.mlp_dim],
            cfg.latent_dim,
            act=layers.SimNorm(cfg),
        )
        self._reward = layers.mlp(
            cfg.latent_dim + cfg.action_dim + effective_head_task_dim,
            2 * [cfg.mlp_dim],
            max(cfg.num_bins, 1),
        )
        self._termination = (
            layers.mlp(cfg.latent_dim + effective_head_task_dim, 2 * [cfg.mlp_dim], 1)
            if cfg.episodic
            else None
        )
        self._pi = layers.mlp(
            cfg.latent_dim + effective_head_task_dim, 2 * [cfg.mlp_dim], 2 * cfg.action_dim
        )
        self._pi_glob = layers.mlp(
            cfg.latent_dim + effective_head_task_dim, 2 * [cfg.mlp_dim], 2 * cfg.action_dim
        )
        self.dual_q_network = bool(getattr(cfg, "dual_q_network", False))
        self.q_mode = "single"
        if self.dual_q_network:
            self._Qs_single = self._make_q_ensemble(effective_head_task_dim)
            self._Qs_glob = self._make_q_ensemble(effective_head_task_dim)
        else:
            self._Qs = self._make_q_ensemble(effective_head_task_dim)

        self.apply(init.weight_init)
        init.zero_(
            [self._reward[-1].weight]
            + [self._q_module(mode).params["2", "weight"] for mode in self._q_modes()]
        )

        self.register_buffer("log_std_min", torch.tensor(cfg.log_std_min))
        self.register_buffer(
            "log_std_dif", torch.tensor(cfg.log_std_max) - self.log_std_min
        )
        self.init()

        self.episode_step = 0
        self.pi_mode = "single"

    def _make_q_ensemble(self, effective_head_task_dim):
        return layers.Ensemble(
            [
                layers.mlp(
                    self.cfg.latent_dim + self.cfg.action_dim + effective_head_task_dim,
                    2 * [self.cfg.mlp_dim],
                    max(self.cfg.num_bins, 1),
                    dropout=self.cfg.dropout,
                )
                for _ in range(self.cfg.num_q)
            ]
        )

    def _q_modes(self):
        return ("single", "glob") if self.dual_q_network else ("shared",)

    def _q_attr_suffix(self, mode=None):
        if not self.dual_q_network:
            return ""
        mode = self.q_mode if mode is None else mode
        assert mode in {"single", "glob"}
        return f"_{mode}"

    def _q_module(self, mode=None):
        if not self.dual_q_network:
            return self._Qs
        return getattr(self, f"_Qs{self._q_attr_suffix(mode)}")

    def _detach_q_module(self, mode=None):
        return getattr(self, f"_detach_Qs{self._q_attr_suffix(mode)}")

    def _target_q_module(self, mode=None):
        return getattr(self, f"_target_Qs{self._q_attr_suffix(mode)}")

    def _detach_q_params(self, mode=None):
        return getattr(self, f"_detach_Qs{self._q_attr_suffix(mode)}_params")

    def _target_q_params(self, mode=None):
        return getattr(self, f"_target_Qs{self._q_attr_suffix(mode)}_params")

    def q_parameters(self, mode=None):
        return self._q_module(mode).parameters()

    def init(self):
        for mode in self._q_modes():
            suffix = self._q_attr_suffix(mode)
            qs = self._q_module(mode)

            # Create params
            detach_params = TensorDictParams(qs.params.data, no_convert=True)
            target_params = TensorDictParams(qs.params.data.clone(), no_convert=True)
            setattr(self, f"_detach_Qs{suffix}_params", detach_params)
            setattr(self, f"_target_Qs{suffix}_params", target_params)

            # Create modules
            with detach_params.data.to("meta").to_module(qs.module):
                detach_qs = deepcopy(qs)
                target_qs = deepcopy(qs)

            # Assign params to modules. This avoids duplicated tensors in the state-dict.
            delattr(detach_qs, "params")
            detach_qs.__dict__["params"] = detach_params
            delattr(target_qs, "params")
            target_qs.__dict__["params"] = target_params
            setattr(self, f"_detach_Qs{suffix}", detach_qs)
            setattr(self, f"_target_Qs{suffix}", target_qs)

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
        q_repr = (
            f"single={self._Qs_single}\nGlobal Q-functions: {self._Qs_glob}"
            if self.dual_q_network
            else self._Qs
        )
        for i, m in enumerate(
            [
                self._encoder,
                self._dynamics,
                self._reward,
                self._termination,
                self._pi,
                self._pi_glob,
                q_repr,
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
        if self.dual_q_network:
            self.set_q_mode(mode)

    def set_q_mode(self, mode):
        """
        Set Q-function mode. Only has an effect when `dual_q_network=true`.
        """
        assert mode in {"single", "glob"}
        self.q_mode = mode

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
        qs = self._q_module()
        qs.apply(init.weight_init)
        init.zero_([qs.params["2", "weight"]])
        self.init()

    def copy_global_q_to_single(self):
        """
        Warm-start single-task Q-functions from the global Q-functions.
        """
        if not self.dual_q_network:
            return
        self._Qs_single.load_state_dict(self._Qs_glob.state_dict())
        self.init()

    def train(self, mode=True):
        """
        Overriding `train` method to keep target Q-networks in eval mode.
        """
        super().train(mode)
        for mode_name in self._q_modes():
            self._target_q_module(mode_name).train(False)
        return self

    def soft_update_target_Q(self):
        """
        Soft-update target Q-networks using Polyak averaging.
        """
        self._target_q_params().lerp_(self._detach_q_params(), self.cfg.tau)

    def _normalize_task(self, task, device):
        if task is None:
            raise ValueError("Task id is required for multitask task embedding.")
        if isinstance(task, int):
            task = torch.tensor([task], device=device)
        elif not isinstance(task, torch.Tensor):
            task = torch.tensor(task, device=device)
        else:
            task = task.to(device, non_blocking=True)
        if task.ndim == 0:
            task = task.unsqueeze(0)
        return task.long()

    def _select_task_embedding_module(self, branch):
        if self.task_emb_mode == "legacy_shared":
            return self._task_emb

        if branch in {"encoder", "dynamics"}:
            return self._task_emb_model
        if branch == "head":
            return self._task_emb_head
        raise ValueError(f"Unknown task embedding branch: {branch}")

    def _branch_dim(self, branch):
        if branch == "encoder":
            return self.encoder_task_dim
        if branch == "dynamics":
            return self.dynamics_task_dim
        if branch == "head":
            return self.head_task_dim
        raise ValueError(f"Unknown task embedding branch: {branch}")

    def task_emb(self, x, task, branch="head"):
        """
        Continuous task embedding for multi-task experiments.
        Retrieves branch-specific task embedding for a given task ID `task`
        and concatenates it to input `x`.
        """
        if not self.use_task_embedding:
            return x

        branch_dim = self._branch_dim(branch)
        if branch_dim == 0:
            return x

        emb_module = self._select_task_embedding_module(branch)
        if emb_module is None:
            return x

        task = self._normalize_task(task, x.device)
        emb = emb_module(task)

        if x.ndim == 3:
            # x: (T, B, D)
            if emb.ndim == 2:
                if emb.shape[0] == x.shape[1]:
                    emb = emb.unsqueeze(0).repeat(x.shape[0], 1, 1)
                elif emb.shape[0] == x.shape[0]:
                    emb = emb.unsqueeze(1).repeat(1, x.shape[1], 1)
                elif emb.shape[0] == 1:
                    emb = emb.unsqueeze(0).repeat(x.shape[0], x.shape[1], 1)
                else:
                    emb = emb[:1].unsqueeze(0).repeat(x.shape[0], x.shape[1], 1)
            elif emb.ndim == 3:
                if emb.shape[0] == 1 and emb.shape[1] == x.shape[1]:
                    emb = emb.repeat(x.shape[0], 1, 1)
                elif emb.shape[0] == x.shape[0] and emb.shape[1] == 1:
                    emb = emb.repeat(1, x.shape[1], 1)
                elif emb.shape[0] == 1 and emb.shape[1] == 1:
                    emb = emb.repeat(x.shape[0], x.shape[1], 1)
            else:
                emb = emb.view(1, 1, -1).repeat(x.shape[0], x.shape[1], 1)

        elif x.ndim == 2:
            # x: (B, D)
            if emb.ndim == 2:
                if emb.shape[0] == 1:
                    emb = emb.repeat(x.shape[0], 1)
                elif emb.shape[0] != x.shape[0]:
                    emb = emb[:1].repeat(x.shape[0], 1)
            elif emb.ndim == 1:
                emb = emb.unsqueeze(0).repeat(x.shape[0], 1)
            elif emb.ndim == 3 and emb.shape[0] == 1:
                emb = emb.squeeze(0)
                if emb.shape[0] == 1:
                    emb = emb.repeat(x.shape[0], 1)
                elif emb.shape[0] != x.shape[0]:
                    emb = emb[:1].repeat(x.shape[0], 1)

        return torch.cat([x, emb], dim=-1)

    def encode(self, obs, task):
        """
        Encodes an observation into its latent representation.
        This implementation assumes a single state-based observation.
        """
        if self.use_task_embedding and self.encoder_task_dim > 0:
            obs = self.task_emb(obs, task, branch="encoder")
        if self.cfg.obs == "rgb" and obs.ndim == 5:
            print("Encoding sequence of rgb images...")
            return torch.stack([self._encoder[self.cfg.obs](o) for o in obs])
        return self._encoder[self.cfg.obs](obs)

    def next(self, z, a, task):
        """
        Predicts the next latent state given the current latent state and action.
        """
        if self.use_task_embedding and self.dynamics_task_dim > 0:
            z = self.task_emb(z, task, branch="dynamics")
        z = torch.cat([z, a], dim=-1)
        # remove stochasticity for deterministic dynamics
        return self._dynamics(z)

    def reward(self, z, a, task):
        """
        Predicts instantaneous (single-step) reward.
        """
        if self.use_task_embedding and self.head_task_dim > 0:
            z = self.task_emb(z, task, branch="head")
        z = torch.cat([z, a], dim=-1)
        return self._reward(z)

    def termination(self, z, task, unnormalized=False):
        """
        Predicts termination signal.
        """
        if self.use_task_embedding and self.head_task_dim > 0:
            z = self.task_emb(z, task, branch="head")
        if unnormalized:
            return self._termination(z)
        return torch.sigmoid(self._termination(z))

    def pi(self, z, task):
        """
        Samples an action from the policy prior.
        The policy prior is a Gaussian distribution with
        mean and (log) std predicted by a neural network.
        """
        if self.use_task_embedding and self.head_task_dim > 0:
            z = self.task_emb(z, task, branch="head")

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

        if self.use_task_embedding and self.head_task_dim > 0:
            z = self.task_emb(z, task, branch="head")

        z = torch.cat([z, a], dim=-1)
        if target:
            qnet = self._target_q_module()
        elif detach:
            qnet = self._detach_q_module()
        else:
            qnet = self._q_module()
        out = qnet(z)

        if return_type == "all":
            return out

        qidx = torch.randperm(self.cfg.num_q, device=out.device)[:2]
        Q = math.two_hot_inv(out[qidx], self.cfg)  # num_bins -> 1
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
