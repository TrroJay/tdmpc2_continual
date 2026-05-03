import torch
import torch.nn.functional as F

from common import math
from common.scale import RunningScale, MultiTaskRunningScale
from common.world_model import WorldModel
from common.layers import api_model_conversion
from tensordict import TensorDict

from torch import autocast


class TDMPC2(torch.nn.Module):
    """
    TD-MPC2 agent. Implements training + inference.
    Can be used for both single-task and multi-task experiments,
    and supports both state and pixel observations.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.device = torch.device("cuda:0")
        self.model = WorldModel(cfg).to(self.device)
        self.optim = torch.optim.Adam(
            [
                {
                    "params": self.model._encoder.parameters(),
                    "lr": self.cfg.lr * self.cfg.enc_lr_scale,
                },
                {"params": self.model._dynamics.parameters()},
                {"params": self.model._reward.parameters()},
                {
                    "params": (
                        self.model._termination.parameters()
                        if self.cfg.episodic
                        else []
                    )
                },
                {"params": self.model._Qs.parameters()},
                {"params": self._task_embedding_parameters()},
            ],
            lr=self.cfg.lr,
            capturable=True,
            fused=True,
        )
        self.pi_optim = torch.optim.Adam(
            self.model._pi.parameters(), lr=self.cfg.lr, eps=1e-5, capturable=True
        )
        self.glob_pi_optim = torch.optim.Adam(
            self.model._pi_glob.parameters(), lr=self.cfg.lr, eps=1e-5, capturable=True
        )
        self.model.eval()
        
        self.scale = MultiTaskRunningScale(cfg)

        # self.glob_scale = RunningScale(cfg)
        self.cfg.iterations += 2 * int(
            cfg.action_dim >= 20
        )  # Heuristic for large action spaces
        self.discount = (
            torch.tensor(
                [self._get_discount(ep_len) for ep_len in cfg.episode_lengths],
                device="cuda:0",
            )
            if self.cfg.multitask
            else self._get_discount(cfg.episode_length)
        )

        self._prev_mean = torch.nn.Buffer(
            torch.zeros(self.cfg.horizon, self.cfg.action_dim, device=self.device)
        )
        # if cfg.compile:
        #     print("Compiling update function with torch.compile...")
        #     self._update = torch.compile(self._update, mode="default")
        #     self.update_pi = torch.compile(self.update_pi, mode="default")

        self.scaler = torch.amp.GradScaler()
        self.optim_mode = "single"
        task_emb_update_mode = self._task_emb_update_mode()
        valid_modes = {"all", "model_all_head_current"}
        if task_emb_update_mode not in valid_modes:
            raise ValueError(
                f"Unknown task_emb_update_mode: {task_emb_update_mode}. "
                "Supported values: all, model_all_head_current."
            )
        if task_emb_update_mode == "model_all_head_current":
            task_emb_mode = getattr(self.cfg, "task_emb_mode", "none")
            if task_emb_mode not in {"split_model_head", "split_dyn_head_noenc"}:
                raise ValueError(
                    "task_emb_update_mode=model_all_head_current requires "
                    "task_emb_mode in {split_model_head, split_dyn_head_noenc}."
                )

    def _task_embedding_parameters(self):
        params = []
        for module_name in ("_task_emb", "_task_emb_model", "_task_emb_head"):
            module = getattr(self.model, module_name, None)
            if module is not None:
                params.extend(list(module.parameters()))
        return params

    def _task_emb_update_mode(self):
        return getattr(self.cfg, "task_emb_update_mode", "all")

    def _should_mask_head_task_emb(self, current_task):
        return (
            self._task_emb_update_mode() == "model_all_head_current"
            and current_task is not None
            and getattr(self.model, "_task_emb_head", None) is not None
        )

    def _current_task_index(self, current_task, num_tasks):
        if isinstance(current_task, torch.Tensor):
            if current_task.numel() != 1:
                raise ValueError(
                    "current_task must be a scalar task id when task_emb_update_mode="
                    "model_all_head_current."
                )
            current_task = int(current_task.item())
        else:
            current_task = int(current_task)
        if current_task < 0 or current_task >= num_tasks:
            raise ValueError(
                f"current_task index out of range: {current_task}. "
                f"Expected 0 <= current_task < {num_tasks}."
            )
        return current_task

    @torch.no_grad()
    def _snapshot_frozen_head_task_emb(self, current_task):
        if not self._should_mask_head_task_emb(current_task):
            return None

        emb = self.model._task_emb_head
        num_tasks = emb.weight.shape[0]
        current_task = self._current_task_index(current_task, num_tasks)

        frozen_mask = torch.ones(
            num_tasks, dtype=torch.bool, device=emb.weight.device
        )
        frozen_mask[current_task] = False
        return {
            "module": emb,
            "mask": frozen_mask,
            "weight": emb.weight.detach()[frozen_mask].clone(),
        }

    @torch.no_grad()
    def _restore_frozen_head_task_emb(self, snapshot):
        if snapshot is None:
            return
        emb = snapshot["module"]
        emb.weight[snapshot["mask"]].copy_(snapshot["weight"])

    @torch.no_grad()
    def _mask_head_task_emb_grad_and_state(self, current_task):
        if not self._should_mask_head_task_emb(current_task):
            return

        emb = self.model._task_emb_head
        num_tasks = emb.weight.shape[0]
        current_task = self._current_task_index(current_task, num_tasks)
        frozen_mask = torch.ones(
            num_tasks, dtype=torch.bool, device=emb.weight.device
        )
        frozen_mask[current_task] = False

        if emb.weight.grad is not None:
            emb.weight.grad[frozen_mask] = 0

        state = self.optim.state.get(emb.weight, None)
        if state:
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                value = state.get(key, None)
                if torch.is_tensor(value) and value.shape == emb.weight.shape:
                    value[frozen_mask] = 0

    @property
    def plan(self):
        _plan_val = getattr(self, "_plan_val", None)
        if _plan_val is not None:
            return _plan_val
        if self.cfg.compile:
            plan = torch.compile(self._plan, mode="default")
            plan = self.plan
        else:
            plan = self._plan
        self._plan_val = plan
        return self._plan_val

    def _get_discount(self, episode_length):
        """
        Returns discount factor for a given episode length.
        Simple heuristic that scales discount linearly with episode length.
        Default values should work well for most tasks, but can be changed as needed.

        Args:
                episode_length (int): Length of the episode. Assumes episodes are of fixed length.

        Returns:
                float: Discount factor for the task.
        """
        frac = episode_length / self.cfg.discount_denom
        return min(
            max((frac - 1) / (frac), self.cfg.discount_min), self.cfg.discount_max
        )

    def save(self, fp):
        """
        Save state dict of the agent to filepath.

        Args:
                fp (str): Filepath to save state dict to.
        """
        torch.save({"model": self.model.state_dict()}, fp)

    def load(self, fp):
        """
        Load a saved state dict from filepath (or dictionary) into current agent.

        Args:
                fp (str or dict): Filepath or state dict to load.
        """
        if isinstance(fp, dict):
            state_dict = fp
        else:
            state_dict = torch.load(
                fp, map_location=torch.get_default_device(), weights_only=False
            )
        state_dict = state_dict["model"] if "model" in state_dict else state_dict
        state_dict = api_model_conversion(self.model.state_dict(), state_dict)
        self.model.load_state_dict(state_dict)
        return

    def load_adapted_net(self, fp):
        """
        Load a saved state dict from filepath (or dictionary) into current agent.

        Args:
                fp (str or dict): Filepath or state dict to load.
        """
        # load state dict
        if isinstance(fp, dict):
            state_dict = fp
        else:
            state_dict = torch.load(fp, map_location=self.device, weights_only=False)
        state_dict = (
            state_dict["model"] if "model" in state_dict else state_dict
        )  # select model part
        state_dict = api_model_conversion(
            self.model.state_dict(), state_dict
        )  # adapt keys if needed

        if getattr(self.cfg, "task_emb_mode", "legacy_shared") in {
            "split_model_head",
            "split_dyn_head_noenc",
        }:
            raise NotImplementedError(
                "TODO: split task embedding checkpoint adaptation is not implemented yet."
            )

        current_state_dict = self.model.state_dict()
        loaded_state_dict = {}

        # Dimensions for splicing logic
        latent_dim = self.cfg.latent_dim
        task_dim = self.cfg.task_dim if getattr(self.cfg, "use_task_embedding", True) else 0

        for k, v_new in current_state_dict.items():
            # print(type(v_new))
            if k in state_dict:
                v_old = state_dict[k]
                if not isinstance(v_new, torch.Tensor) or not isinstance(
                    v_old, torch.Tensor
                ):
                    print(f"Skipping non-tensor parameter {k}")
                    break
                if (
                    ("_pi" in k)
                    # or ("_task_emb" in k)
                    or ("_Qs" in k)
                    or ("_target_Qs_params" in k)
                    or ("_detach_Qs_params" in k)
                ):
                    print(f"{k} skipped for policy network re-initialization.")
                    continue
                # if "_task_emb" in k:
                #     v_old = v_old[0, :]
                if v_new.shape == v_old.shape:
                    loaded_state_dict[k] = v_old
                else:
                    # the structure change is: [z, a] -> [z, task, a] or [z] -> [z, task]
                    # Check if mismatch is only in the last dimension (input features)
                    if (
                        v_new.ndim == v_old.ndim
                        and v_new.shape[:-1] == v_old.shape[:-1]
                    ):
                        new_in = v_new.shape[-1]
                        old_in = v_old.shape[-1]

                        # We expect new_in > old_in due to added task_dim
                        if new_in > old_in and self.cfg.multitask:
                            print(f"Adapting layer {k}: {v_old.shape} -> {v_new.shape}")
                            # clone method ensures we have a separate copy
                            param = (
                                v_new.clone()
                            )  # Start with initialized weights (random task emb)

                            # 1. Copy latent part (0 : latent_dim)
                            # Assuming latent_dim is consistent (e.g. 512)
                            if old_in >= latent_dim:
                                param[..., :latent_dim] = v_old[..., :latent_dim]

                                # 2. Copy action part if it exists (latent_dim : end) -> (latent_dim + task_dim : end)
                                action_part_size = old_in - latent_dim
                                if action_part_size > 0:
                                    # Ensure dimensions match expectation: new = latent + task + action
                                    if (
                                        new_in
                                        == latent_dim + task_dim + action_part_size
                                    ):
                                        param[..., latent_dim + task_dim :] = v_old[
                                            ..., latent_dim:
                                        ]
                                    else:
                                        print(
                                            f"Warning: Shape mismatch for {k} action part. Expected {latent_dim + task_dim + action_part_size}, got {new_in}. Only latent part loaded."
                                        )

                                loaded_state_dict[k] = param
                                continue

            # If key not in checkpoint or shape mismatch not handled, keep current initialization
            if k not in loaded_state_dict:
                loaded_state_dict[k] = v_new

        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in loaded_state_dict:
                    param.data.copy_(loaded_state_dict[name])
            for name, buf in self.model.named_buffers():
                if name in loaded_state_dict:
                    buf.data.copy_(loaded_state_dict[name])

        print(f"Successfully loaded weights from {fp} with task embedding adaptation.")

    @torch.no_grad()
    def act(self, obs, t0=False, eval_mode=False, task=None, mode="online"):
        """
        Select an action by planning in the latent space of the world model.

        Args:
                obs (torch.Tensor): Observation from the environment.
                t0 (bool): Whether this is the first observation in the episode.
                eval_mode (bool): Whether to use the mean of the action distribution.
                task (int): Task index (only used for multi-task experiments).

        Returns:
                torch.Tensor: Action to take in the environment.
        """
        if mode == "online":
            obs = obs.to(self.device, non_blocking=True).unsqueeze(0)
            if task is not None:
                task = torch.tensor([task], device=self.device)
            # In online training, we use MPC for action selection
            if self.cfg.mpc:
                return self.plan(obs, t0=t0, eval_mode=eval_mode, task=task).cpu()
            z = self.model.encode(obs, task)
            action, info = self.model.pi(z, task)
            if eval_mode:
                action = info["mean"]
            return action[0].cpu()
        elif mode == "virtual":
            obs = obs.to(self.device, non_blocking=True).unsqueeze(0)
            # print("obs shape in virtual mode:", obs.shape)
            if task is not None:
                task = torch.tensor([task], device=self.device)
            if self.cfg.mpc:
                return self.plan(
                    obs,
                    t0=t0,
                    eval_mode=eval_mode,
                    task=task,
                    mode="virtual",
                ).cpu()
            action, info = self.model.pi(obs, task)
            if eval_mode:
                action = info["mean"]
            return action[0].cpu()

    @torch.no_grad()
    def step(self, z, action, task=None):
        """

        Args:
                obs (torch.Tensor): Observation from the environment.
                task (int): Task index (only used for multi-task experiments).
        Returns:
                torch.Tensor: Next latent state after taking action.
        """
        z = z.unsqueeze(0).to(self.device, non_blocking=True)
        action = action.unsqueeze(0).to(self.device, non_blocking=True)
        if task is not None and isinstance(task, torch.Tensor):
            task = task.to(self.device, non_blocking=True)
        z, reward, done, info = self.model.step(
            z,
            action,
            task,
        )
        z = z.squeeze(0)
        reward = reward.squeeze(0)
        return z, reward, done, info

    def init_state(self, obs, task=None):
        """
        Initialize latent state from observation.

        Args:
                obs (torch.Tensor): Observation from the environment.
                task (int): Task index (only used for multi-task experiments).
        Returns:
                torch.Tensor: Latent state.
        """
        # print(obs.shape)
        obs = obs.unsqueeze(0).to(self.device, non_blocking=True)
        z = self.model.encode(obs, task)
        z = z.squeeze(0)
        # print("z.shape", z.shape)
        return z

    @torch.no_grad()
    def _estimate_value(self, z, actions, task):
        """Estimate value of a trajectory starting at latent state z and executing given actions."""
        G, discount = 0, 1
        termination = torch.zeros(
            self.cfg.num_samples, 1, dtype=torch.float32, device=z.device
        )
        if self.cfg.multitask:
        # 确保 task 是 tensor，只查询一次
            task_tensor = task if isinstance(task, torch.Tensor) else torch.tensor([task], device=z.device)
            discount_step = self.discount[task_tensor]
        else:
            discount_step = self.discount
        for t in range(self.cfg.horizon):
            reward = math.two_hot_inv(self.model.reward(z, actions[t], task), self.cfg)
            z = self.model.next(z, actions[t], task)
            G = G + discount * (1 - termination) * reward
            discount = discount * discount_step
            if self.cfg.episodic:
                termination = torch.clip(
                    termination + (self.model.termination(z, task) > 0.5).float(),
                    max=1.0,
                )
        action, _ = self.model.pi(z, task)
        return G + discount * (1 - termination) * self.model.Q(
            z, action, task, return_type="avg"
        )

    def reset_pi_optim(self, mode):
        assert mode in ["single", "glob"], "Invalid optim mode"
        self.optim_mode = mode
        if mode == "single":
            self.pi_optim = torch.optim.Adam(
                self.model._pi.parameters(), lr=self.cfg.lr, eps=1e-5, capturable=True
            )
        elif mode == "glob":
            self.glob_pi_optim = torch.optim.Adam(
                self.model._pi_glob.parameters(),
                lr=self.cfg.lr,
                eps=1e-5,
                capturable=True,
            )

    @torch.no_grad()
    def _plan(self, obs, t0=False, eval_mode=False, task=None, mode="online"):
        """
        Plan a sequence of actions using the learned world model.

        Args:
                z (torch.Tensor): Latent state from which to plan.
                t0 (bool): Whether this is the first observation in the episode.
                eval_mode (bool): Whether to use the mean of the action distribution.
                task (Torch.Tensor): Task index (only used for multi-task experiments).

        Returns:
                torch.Tensor: Action to take in the environment.
        """
        # Sample policy trajectories
        if mode == "online":
            z = self.model.encode(obs, task)  # encode observation to latent state
        elif mode == "virtual":
            z = obs  # in virtual mode, obs is already latent state
            # print("Virtual mode planning with z shape:", z.shape)
        if self.cfg.num_pi_trajs > 0:
            pi_actions = torch.empty(
                self.cfg.horizon,
                self.cfg.num_pi_trajs,
                self.cfg.action_dim,
                device=self.device,
            )
            _z = z.repeat(self.cfg.num_pi_trajs, 1)
            # use only pi and dynamics to sample actions
            for t in range(self.cfg.horizon - 1):
                # print("_z.shape", _z.shape)
                pi_actions[t], _ = self.model.pi(_z, task)
                _z = self.model.next(_z, pi_actions[t], task)
            pi_actions[-1], _ = self.model.pi(_z, task)

        # Initialize state and parameters
        z = z.repeat(self.cfg.num_samples, 1)
        mean = torch.zeros(self.cfg.horizon, self.cfg.action_dim, device=self.device)
        std = torch.full(
            (self.cfg.horizon, self.cfg.action_dim),
            self.cfg.max_std,
            dtype=torch.float,
            device=self.device,
        )
        if not t0:
            mean[:-1] = self._prev_mean[1:]
        actions = torch.empty(
            self.cfg.horizon,
            self.cfg.num_samples,
            self.cfg.action_dim,
            device=self.device,
        )
        if self.cfg.num_pi_trajs > 0:
            actions[:, : self.cfg.num_pi_trajs] = pi_actions

        # Iterate MPPI
        for _ in range(self.cfg.iterations):

            # Sample actions
            r = torch.randn(
                self.cfg.horizon,
                self.cfg.num_samples - self.cfg.num_pi_trajs,
                self.cfg.action_dim,
                device=std.device,
            )
            actions_sample = mean.unsqueeze(1) + std.unsqueeze(1) * r
            actions_sample = actions_sample.clamp(-1, 1)
            actions[:, self.cfg.num_pi_trajs :] = actions_sample
            if self.cfg.multitask:
                actions = actions * self.model._action_masks[task]

            # Compute elite actions
            value = self._estimate_value(z, actions, task).nan_to_num(0)
            elite_idxs = torch.topk(
                value.squeeze(1), self.cfg.num_elites, dim=0
            ).indices
            elite_value, elite_actions = value[elite_idxs], actions[:, elite_idxs]

            # Update parameters
            max_value = elite_value.max(0).values
            score = torch.exp(self.cfg.temperature * (elite_value - max_value))
            score = score / score.sum(0)
            mean = (score.unsqueeze(0) * elite_actions).sum(dim=1) / (
                score.sum(0) + 1e-9
            )
            std = (
                (score.unsqueeze(0) * (elite_actions - mean.unsqueeze(1)) ** 2).sum(
                    dim=1
                )
                / (score.sum(0) + 1e-9)
            ).sqrt()
            std = std.clamp(self.cfg.min_std, self.cfg.max_std)
            if self.cfg.multitask:
                mean = mean * self.model._action_masks[task]
                std = std * self.model._action_masks[task]

        # Select action
        rand_idx = math.gumbel_softmax_sample(score.squeeze(1))
        actions = torch.index_select(elite_actions, 1, rand_idx).squeeze(1)
        a, std = actions[0], std[0]
        if not eval_mode:
            a = a + std * torch.randn(self.cfg.action_dim, device=std.device)
        self._prev_mean.copy_(mean)
        return a.clamp(-1, 1)

    def update_pi(self, zs, task):
        """
        Update policy using a sequence of latent states.

        Args:
                zs (torch.Tensor): Sequence of latent states.
                task (torch.Tensor): Task index (only used for multi-task experiments).

        Returns:
                float: Loss of the policy update.
        """
        action, info = self.model.pi(zs, task)
        qs = self.model.Q(zs, action, task, return_type="avg", detach=True)

        self.scale.update(
            qs[0],task
        )  # scale Q values according to tasks, use only real data
        qs = self.scale(qs,task)

        # Loss is a weighted sum of Q-values
        rho = torch.pow(self.cfg.rho, torch.arange(len(qs), device=self.device))
        pi_loss = (
            -(self.cfg.entropy_coef * info["scaled_entropy"] + qs).mean(dim=(1, 2))
            * rho
        ).mean()
        pi_loss.backward()
        if self.optim_mode == "glob":
            policy_params = self.model._pi_glob.parameters()
            policy_optim = self.glob_pi_optim
        elif self.optim_mode == "single":
            policy_params = self.model._pi.parameters()
            policy_optim = self.pi_optim
        else:
            raise ValueError(f"Invalid optim_mode: {self.optim_mode}")

        pi_grad_norm = torch.nn.utils.clip_grad_norm_(
            policy_params, self.cfg.grad_clip_norm
        )
        policy_optim.step()
        policy_optim.zero_grad(set_to_none=True)

        info = TensorDict(
            {
                "pi_loss": pi_loss,
                "pi_grad_norm": pi_grad_norm,
                "pi_entropy": info["entropy"],
                "pi_scaled_entropy": info["scaled_entropy"],
                "pi_scale": self.scale.value,
            }
        )
        return info

    @torch.no_grad()
    def _td_target(self, next_z, reward, terminated, task):
        """
        Compute the TD-target from a reward and the observation at the following time step.

        Args:
                next_z (torch.Tensor): Latent state at the following time step.
                reward (torch.Tensor): Reward at the current time step.
                terminated (torch.Tensor): Termination signal at the current time step.
                task (torch.Tensor): Task index (only used for multi-task experiments).

        Returns:
                torch.Tensor: TD-target.
        """
        action, _ = self.model.pi(next_z, task)  # choose the best action
        discount = (
            self.discount[task].unsqueeze(-1) if self.cfg.multitask else self.discount
        )
        return reward + discount * (1 - terminated) * self.model.Q(
            next_z, action, task, return_type="min", target=True
        ) # (Horizon, Batch, 1)

    def _update(
        self,
        obs,
        action,
        reward,
        terminated,
        task=None,
        pi_batch_size=None,
        current_task=None,
    ):
        head_task_emb_snapshot = self._snapshot_frozen_head_task_emb(current_task)
        # Clear stale grads (e.g., from previous policy updates) before model backward.
        self.optim.zero_grad(set_to_none=True)

        # Compute targets
        
        with torch.no_grad():

            next_z = self.model.encode(obs[1:], task)
            # compute td targets from 5 Q values
            td_targets = self._td_target(next_z, reward, terminated, task)

        # Prepare for update
        self.model.train()

        # Latent rollout

        with autocast(device_type=self.device.type):

            # note: task_emb is not included here
            zs = torch.empty(
                self.cfg.horizon + 1,  # horizon = 3
                self.cfg.batch_size,
                self.cfg.latent_dim,  # latent_dim = 512
                device=self.device,
            )
            z = self.model.encode(obs[0], task)
            zs[0] = z
            consistency_loss = 0
            for t, (_action, _next_z) in enumerate(
                zip(action.unbind(0), next_z.unbind(0))
            ):
                z = self.model.next(z, _action, task)
                consistency_loss = (
                    consistency_loss + F.mse_loss(z, _next_z) * self.cfg.rho**t
                )
                zs[t + 1] = z

            # Predictions
            _zs = zs[:-1]
            # return all Q values for value loss computation
            qs = self.model.Q(_zs, action, task, return_type="all")
            reward_preds = self.model.reward(_zs, action, task)
            if self.cfg.episodic:
                termination_pred = self.model.termination(
                    zs[1:], task, unnormalized=True
                )
                
            H = self.cfg.horizon
            rho = torch.pow(self.cfg.rho, torch.arange(H, device=self.device))

            # 2. 预测值展开
            # reward_preds: (H, B, C), reward: (H, B)
            # qs: (num_q, H, B, C), td_targets: (H, B)
            
            # --- 优化：Reward Loss 向量化 ---
            # 将 H 和 B 维度合并，一次性计算全量数据的 SoftCE
            reward_loss_all = math.soft_ce(
                reward_preds.flatten(0, 1), # (H*B, C)
                reward.flatten(0, 1),       # (H*B)
                self.cfg
            ).view(H, -1)                   # 还原回 (H, B)
            
            # 对 B 维度求均值，再与 rho 向量进行点积
            reward_loss = (reward_loss_all.mean(dim=1) * rho).mean()

            # --- 优化：Value Loss 向量化 ---
            num_q = self.cfg.num_q
            # 将所有 Q 网络的预测展平 (num_q * H * B, C)
            qs_flat = qs.flatten(0, 2) 
            
            # 将 TD 目标也对应的展开 (num_q * H * B, C)
            # 先在第 0 维增加一维并扩展 num_q 次，然后展平
            num_q, H, B, _ = qs.shape
            target_flat = td_targets.unsqueeze(0).expand(num_q, H, B, -1).flatten(0, 2) 
            # fratten from (num_q, H, B, 1) to (num_q*H*B, 1)
            
            value_loss_all = math.soft_ce(
                qs_flat, 
                target_flat, 
                self.cfg
            ).view(num_q, H, -1)           # 还原为 (num_q, H, B)
            
            # 先对 B 维度和 num_q 维度求均值，最后加权 rho
            value_loss = (value_loss_all.mean(dim=(0, 2)) * rho).mean()

            consistency_loss = consistency_loss / self.cfg.horizon
            # reward_loss = reward_loss / self.cfg.horizon
            if self.cfg.episodic:
                termination_loss = F.binary_cross_entropy_with_logits(
                    termination_pred, terminated
                )
            else:
                termination_loss = 0.0
            value_loss = value_loss / (self.cfg.horizon * self.cfg.num_q)
            total_loss = (
                self.cfg.consistency_coef * consistency_loss
                + self.cfg.reward_coef * reward_loss
                + self.cfg.termination_coef * termination_loss
                + self.cfg.value_coef * value_loss
            )

        # Update model
        # total_loss.backward()
        self.scaler.scale(total_loss).backward()
        self.scaler.unscale_(self.optim)
        self._mask_head_task_emb_grad_and_state(current_task)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg.grad_clip_norm
        )

        # self.optim.step()
        self.scaler.step(self.optim)
        self.scaler.update()
        self._restore_frozen_head_task_emb(head_task_emb_snapshot)

        self.optim.zero_grad(set_to_none=True)

        # Update policy
        zs_pi = zs.detach()
        task_pi = task
        if pi_batch_size is not None:
            zs_pi = zs_pi[:, :pi_batch_size]
            if task_pi is not None:
                task_pi = task_pi[:pi_batch_size]
        pi_info = self.update_pi(zs_pi, task_pi)
        self._restore_frozen_head_task_emb(head_task_emb_snapshot)
        self.optim.zero_grad(set_to_none=True)

        # Update target Q-functions
        self.model.soft_update_target_Q()

        # Return training statistics
        self.model.eval()
        info = TensorDict(
            {
                "consistency_loss": consistency_loss,
                "reward_loss": reward_loss,  # reward prediction loss
                "value_loss": value_loss,  # Q value loss
                "termination_loss": termination_loss,
                "total_loss": total_loss,
                "grad_norm": grad_norm,
            }
        )
        if self.cfg.episodic:
            info.update(
                math.termination_statistics(
                    torch.sigmoid(termination_pred[-1]), terminated[-1]
                )
            )
        info.update(pi_info)

        return info.detach().mean()


    def _virtual_update(self, obs_z, action, reward, terminated, task=None):
        # obs: [horizon+1, batch_size, obs_dim]
        # Compute targets

        with torch.no_grad():
            # encode next observations (obs[1:])
            if obs_z.shape[-1] == self.cfg.latent_dim:
                next_z = obs_z[1:]
            else:
                next_z = self.model.encode(obs_z[1:], task)
            # compute td targets from 5 Q values
            td_targets = self._td_target(next_z, reward, terminated, task)

        # Prepare for update
        self.model.train()

        # Freeze parameters except Pi and Q
        frozen_modules = [
            self.model._encoder,
            self.model._dynamics,
            self.model._reward,
        ]
        if self.cfg.episodic:
            frozen_modules.append(self.model._termination)
        for module_name in ("_task_emb", "_task_emb_model", "_task_emb_head"):
            module = getattr(self.model, module_name, None)
            if module is not None:
                frozen_modules.append(module)

        for module in frozen_modules:
            for param in module.parameters():
                param.requires_grad = False

        try:
            with autocast(device_type=self.device.type):
                # Latent rollout (no grad for dynamics)
                with torch.no_grad():
                    zs = torch.empty(
                        self.cfg.horizon + 1,
                        self.cfg.batch_size,
                        self.cfg.latent_dim,
                        device=self.device,
                    )
                    if obs_z.shape[-1] == self.cfg.latent_dim:
                        z = obs_z[0]
                    else:
                        z = self.model.encode(obs_z[0], task)
                    zs[0] = z
                    consistency_loss = 0
                    for t, (_action, _next_z) in enumerate(
                        zip(action.unbind(0), next_z.unbind(0))
                    ):
                        z = self.model.next(z, _action, task)
                        consistency_loss = (
                            consistency_loss + F.mse_loss(z, _next_z) * self.cfg.rho**t
                        )
                        zs[t + 1] = z

                    _zs = zs[:-1]

                    # Q-function update
                qs = self.model.Q(_zs, action, task, return_type="all")

                # Compute other losses for monitoring (no grad)
                with torch.no_grad():
                    
                    reward_preds = self.model.reward(_zs, action, task)
                    if self.cfg.episodic:
                        termination_pred = self.model.termination(
                            zs[1:], task, unnormalized=True
                        )

                    H = self.cfg.horizon
                    rho = torch.pow(self.cfg.rho, torch.arange(H, device=self.device))

                    reward_loss_all = math.soft_ce(
                        reward_preds.flatten(0, 1), # (H*B, C)
                        reward.flatten(0, 1),       # (H*B)
                        self.cfg
                    ).view(H, -1)                   # 还原回 (H, B)
                    
                    reward_loss = (reward_loss_all.mean(dim=1) * rho).mean()

                    

                    consistency_loss = consistency_loss / self.cfg.horizon
                    if self.cfg.episodic:
                        termination_loss = F.binary_cross_entropy_with_logits(
                            termination_pred, terminated
                        )
                    else:
                        termination_loss = 0.0
                
                num_q = self.cfg.num_q
                qs_flat = qs.flatten(0, 2) 

                num_q, H, B, _ = qs.shape
                target_flat = td_targets.unsqueeze(0).expand(num_q, H, B, -1).flatten(0, 2) 
                # fratten from (num_q, H, B, 1) to (num_q*H*B, 1)
                
                value_loss_all = math.soft_ce(
                    qs_flat, 
                    target_flat, 
                    self.cfg
                ).view(num_q, H, -1)           # 还原为 (num_q, H, B)
                
                value_loss = (value_loss_all.mean(dim=(0, 2)) * rho).mean()

                total_loss = self.cfg.value_coef * value_loss

            # Update Q
            self.scaler.scale(total_loss).backward()
            self.scaler.unscale_(self.optim)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.grad_clip_norm
            )
            self.scaler.step(self.optim)
            self.scaler.update()
            self.optim.zero_grad(set_to_none=True)

            # Update Policy
            pi_info = self.update_pi(zs.detach(), task)

            # Update target Q-functions
            self.model.soft_update_target_Q()

        finally:
            # Unfreeze
            for module in frozen_modules:
                for param in module.parameters():
                    param.requires_grad = True

        # Return training statistics
        self.model.eval()
        info = TensorDict(
            {
                "consistency_loss": consistency_loss,
                "reward_loss": reward_loss,
                "value_loss": value_loss,
                "termination_loss": termination_loss,
                "total_loss": total_loss,
            }
        )
        info.update(pi_info)

        return info.detach().mean()

    def update(self, buffer, buffer_glob=None, mode="basic", current_task=None):
        """
        Main update function. Corresponds to one iteration of model learning.

        Args:
                buffer (common.buffer.Buffer): Replay buffer.

        Returns:
                dict: Dictionary of training statistics.
        """
        obs, action, reward, terminated, task = buffer.sample()

        pi_batch_size = None
        if mode in {"dynamic_maintain", "dynamic_maintain_pi_replay"} and buffer_glob is not None:
            batch_size = self.cfg.batch_size
            ratio_mix = getattr(self.cfg, "ratio_mix", 0.5)
            n_glob = int(batch_size * ratio_mix)
            n_curr = batch_size - n_glob

            # Slice current
            obs = obs[:, :n_curr]
            action = action[:, :n_curr]
            reward = reward[:, :n_curr]
            terminated = terminated[:, :n_curr]
            if task is not None:
                task = task[:n_curr]

            # Sample global
            obs_g, action_g, reward_g, terminated_g, task_g = buffer_glob.sample()

            # Slice global and Concat
            obs = torch.cat([obs, obs_g[:, :n_glob]], dim=1)
            action = torch.cat([action, action_g[:, :n_glob]], dim=1)
            reward = torch.cat([reward, reward_g[:, :n_glob]], dim=1)
            terminated = torch.cat([terminated, terminated_g[:, :n_glob]], dim=1)
            if task is not None and task_g is not None:
                task = torch.cat([task, task_g[:n_glob]], dim=0)
            elif task is None and task_g is not None:
                # Assuming task is required if one buffer has it
                pass

            if mode == "dynamic_maintain" and not getattr(self.cfg, "dynamic_maintain_full_update", False):
                pi_batch_size = n_curr

        kwargs = {}
        if task is not None:
            kwargs["task"] = task
        if pi_batch_size is not None:
            kwargs["pi_batch_size"] = pi_batch_size
        if current_task is not None:
            kwargs["current_task"] = current_task

        torch.compiler.cudagraph_mark_step_begin()
        return self._update(obs, action, reward, terminated, **kwargs)

    def virtual_update(self, buffer, buffer_synthetic=None):
        """
        Virtual update function for dynamics maintenance.

        Args:
                buffer (common.buffer.Buffer): Replay buffer (synthetic data).
                global_buffer (common.buffer.Buffer): Global replay buffer (real data).
        Returns:
                dict: Dictionary of training statistics.
        """
        if buffer_synthetic is None:
            obs, action, reward, terminated, task = buffer.sample()
        else:
            # Sample from both buffers
            batch_size = self.cfg.batch_size
            n_real = int(self.cfg.real_data_ratio * batch_size)
            n_syn = batch_size - n_real

            # Real data (needs encoding)
            obs_real, act_real, rew_real, term_real, task_real = buffer.sample()

            obs_real = obs_real[:, :n_real]
            act_real = act_real[:, :n_real]
            rew_real = rew_real[:, :n_real]
            term_real = term_real[:, :n_real]
            if task_real is not None:
                task_real = task_real[:n_real]

            # Synthetic data (already latent)
            obs_syn, act_syn, rew_syn, term_syn, task_syn = buffer_synthetic.sample()
            obs_syn = obs_syn[:, :n_syn]
            act_syn = act_syn[:, :n_syn]
            rew_syn = rew_syn[:, :n_syn]
            term_syn = term_syn[:, :n_syn]
            if task_syn is not None:
                task_syn = task_syn[:n_syn]
            # print("obs_syn shape:", obs_syn.shape)
            # print("task_syn shape:", task_syn.shape)

            # Encode real observations
            with torch.no_grad():
                obs_real = obs_real.squeeze(0)
                z_real = self.model.encode(obs_real, task_real)

            # Concatenate
            obs = torch.cat([z_real, obs_syn], dim=1)
            action = torch.cat([act_real, act_syn], dim=1)
            reward = torch.cat([rew_real, rew_syn], dim=1)
            terminated = torch.cat([term_real, term_syn], dim=1)

            if task_real is not None and task_syn is not None:
                task = torch.cat([task_real, task_syn], dim=0)
            else:
                task = None

        kwargs = {}
        if task is not None:
            kwargs["task"] = task
        return self._virtual_update(obs, action, reward, terminated, **kwargs)

    @torch.no_grad()
    def cal_episodes_value(
        self, obs, action, reward, terminated, task=None, mode="basic"
    ) -> torch.Tensor:
        """
        Calculate the value of a trajectory based on prediction error.

        Args:
                obs (torch.Tensor): Observations.
                action (torch.Tensor): Actions.
                reward (torch.Tensor): Rewards.
                terminated (torch.Tensor): Termination signals.
                task (torch.Tensor): Task index (only used for multi-task experiments).

        Returns:
                torch.Tensor: Estimated value of the trajectory.
        """
        self.model.eval()
        device = self.device

        # Move inputs to device
        obs = obs.to(device)
        action = action.to(device)
        reward = reward.to(device)
        if task is not None:
            task = task.to(device)

        # Encode observations
        z = self.model.encode(obs, task)

        # Prepare inputs and targets (predict t+1 from t)
        z_curr = z[:, :-1]  # [episodes, length-1, latent_dim]
        z_next_target = z[:, 1:]
        action_curr = action[:, 1:]  # [episodes, length-1, action_dim]
        reward_curr = reward[:, 1:]  # [episodes, length-1]

        # Flatten for batch processing
        E, L_minus_1, D = z_curr.shape
        # print(f"Episodes: {E}, Length-1: {L_minus_1}, Latent Dim: {D}")
        z_curr_flat = z_curr.reshape(-1, D)  # [E*(L-1), latent_dim]
        action_curr_flat = action_curr.reshape(-1, action_curr.shape[-1])
        # print("shape of z", z_curr_flat.shape)
        # print("shape of action", action_curr_flat.shape)

        task_flat = None
        if task is not None:
            if task.ndim == 2:
                task_flat = task[:, :-1]
                task_flat = task_flat.reshape(-1)
            elif task.ndim == 1:  # Assuming task per episode
                task_flat = task.unsqueeze(1).repeat(1, L_minus_1).reshape(-1)
            else:
                task_flat = task

        print("task shape:", task_flat.shape)
        # Predict
        z_next_pred_flat = self.model.next(z_curr_flat, action_curr_flat, task_flat)
        reward_pred_flat = self.model.reward(z_curr_flat, action_curr_flat, task_flat)
        reward_curr = reward_curr.reshape(-1, 1)
        # print("current reward shape:", reward_curr.shape)
        # print("top 10 reward curr:", reward_curr[:5])

        # Calculate per-sample reward loss
        # mean(dim=-1) on shape (Batch, 1) is equivalent to squeeze(-1), resulting in (Batch,)
        reward_loss = math.soft_ce(reward_pred_flat, reward_curr, self.cfg).squeeze(-1)
        # Reshape back to  to match consistency_loss

        if mode == "basic":
            reward_loss = reward_loss.view(E, L_minus_1)  # (E, L-1)
            z_next_pred = z_next_pred_flat.view(E, L_minus_1, D)
        elif mode == "slice":
            z_next_pred = z_next_pred_flat
            z_next_target = z_next_target.reshape(-1, D)

        # Calculate MSE
        consistency_loss = F.mse_loss(
            z_next_pred, z_next_target, reduction="none"
        ).mean(
            dim=-1
        )  # [E, L-1]
        # reward_loss = F.mse_loss(reward_pred, reward_curr, reduction="none").squeeze(-1)

        # Sum over trajectory
        if mode == "basic":
            traj_value = (
                self.cfg.consistency_coef
                * consistency_loss
                # + self.cfg.reward_coef * reward_loss
            ).sum(
                dim=1
            )  # [E,L-1] -> [E]
        else:
            traj_value = (
                self.cfg.consistency_coef
                * consistency_loss
                # + self.cfg.reward_coef * reward_loss
            )
        print(traj_value.shape)

        return traj_value.cpu()
    

    def _update_dynamic(self, obs, action, reward, terminated, task=None):
        """
        _update_dynamic
                Bind pi & Q network update for dynamic maintain
        Args:
                obs (torch.Tensor): Observations.
                action (torch.Tensor): Actions.
                reward (torch.Tensor): Rewards.
                terminated (torch.Tensor): Termination signals.
                task (torch.Tensor): Task index (only used for multi-task experiments).
        Returns:
        """
        # Compute targets
        with torch.no_grad():
            # encode next observations (obs[1:])
            next_z = self.model.encode(obs[1:], task)
            # compute td targets from 5 Q values
            td_targets = self._td_target(next_z, reward, terminated, task)

        # Prepare for update
        self.model.train()

        # Latent rollout

        with autocast(device_type=self.device.type):
            # note: task_emb is not included here
            zs = torch.empty(
                self.cfg.horizon + 1,  # horizon = 3
                self.cfg.batch_size,
                self.cfg.latent_dim,  # latent_dim = 512
                device=self.device,
            )
            z = self.model.encode(obs[0], task)
            zs[0] = z
            consistency_loss = 0
            for t, (_action, _next_z) in enumerate(
                zip(action.unbind(0), next_z.unbind(0))
            ):
                z = self.model.next(z, _action, task)
                consistency_loss = (
                    consistency_loss + F.mse_loss(z, _next_z) * self.cfg.rho**t
                )
                zs[t + 1] = z

            # Predictions
            _zs = zs[:-1]
            # return all Q values for value loss computation
            qs = self.model.Q(_zs, action, task, return_type="all")
            reward_preds = self.model.reward(_zs, action, task)
            if self.cfg.episodic:
                termination_pred = self.model.termination(
                    zs[1:], task, unnormalized=True
                )
                
            # Compute losses
            reward_loss, value_loss = 0, 0
            for t, (
                rew_pred_unbind,
                rew_unbind,
                td_targets_unbind,
                qs_unbind,
            ) in enumerate(
                zip(
                    reward_preds.unbind(0),
                    reward.unbind(0),
                    td_targets.unbind(0),
                    qs.unbind(1),
                )
            ):
                reward_loss = (
                    reward_loss
                    + math.soft_ce(rew_pred_unbind, rew_unbind, self.cfg).mean()
                    * self.cfg.rho**t
                )
                for _, qs_unbind_unbind in enumerate(qs_unbind.unbind(0)):
                    value_loss = (
                        value_loss
                        + math.soft_ce(
                            qs_unbind_unbind, td_targets_unbind, self.cfg
                        ).mean()
                        * self.cfg.rho**t
                    )

            consistency_loss = consistency_loss / self.cfg.horizon
            reward_loss = reward_loss / self.cfg.horizon
            if self.cfg.episodic:
                termination_loss = F.binary_cross_entropy_with_logits(
                    termination_pred, terminated
                )
            else:
                termination_loss = 0.0
            value_loss = value_loss / (self.cfg.horizon * self.cfg.num_q)
            total_loss = (
                self.cfg.consistency_coef * consistency_loss
                + self.cfg.reward_coef * reward_loss
                + self.cfg.termination_coef * termination_loss
                + self.cfg.value_coef * value_loss
            )

        # Update model, scaler for autocast
        # total_loss.backward()
        self.scaler.scale(total_loss).backward()
        self.scaler.unscale_(self.optim)

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg.grad_clip_norm
        )

        # self.optim.step()
        self.scaler.step(self.optim)
        self.scaler.update()

        self.optim.zero_grad(set_to_none=True)

        # # Update policy
        # pi_info = self.update_pi(zs.detach(), task)

        # # Update target Q-functions
        self.model.soft_update_target_Q()

        # Return training statistics
        self.model.eval()
        info = TensorDict(
            {
                "consistency_loss": consistency_loss,
                "reward_loss": reward_loss,  # reward prediction loss
                "value_loss": value_loss,  # Q value loss
                "termination_loss": termination_loss,
                "total_loss": total_loss,
                "grad_norm": grad_norm,
            }
        )
        if self.cfg.episodic:
            info.update(
                math.termination_statistics(
                    torch.sigmoid(termination_pred[-1]), terminated[-1]
                )
            )

        return info.detach().mean()
