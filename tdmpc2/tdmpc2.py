from copy import deepcopy

import torch
import torch.nn.functional as F

from common.scale import RunningScale, MultiTaskRunningScale
from common.world_model import WorldModel
from common.layers import api_model_conversion
from tensordict import TensorDict
from tdmpc2_agent import TDMPC2PlanningMixin, TDMPC2UpdateMixin


class TDMPC2(TDMPC2PlanningMixin, TDMPC2UpdateMixin, torch.nn.Module):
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
                {"params": self._q_parameters()},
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
        self._old_global_teacher = None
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

    def snapshot_old_global_teacher(self):
        self._old_global_teacher = deepcopy(self.model).eval()
        for param in self._old_global_teacher.parameters():
            param.requires_grad_(False)

    def clear_old_global_teacher(self):
        self._old_global_teacher = None

    def _q_parameters(self):
        if getattr(self.model, "dual_q_network", False):
            return list(self.model.q_parameters("single")) + list(
                self.model.q_parameters("glob")
            )
        return list(self.model.q_parameters())

    def reset_q_optim_state(self, mode):
        if not getattr(self.model, "dual_q_network", False):
            return
        for param in self.model.q_parameters(mode):
            self.optim.state.pop(param, None)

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

    def save_training_state(self, fp, save_optimizer=True):
        """
        Save model weights and optimizer state for training-stage checkpoints.
        """
        checkpoint = {
            "model": self.model.state_dict(),
            "optim_mode": self.optim_mode,
            "old_global_teacher": (
                None
                if self._old_global_teacher is None
                else self._old_global_teacher.state_dict()
            ),
        }
        if save_optimizer:
            checkpoint.update(
                {
                    "optimizer": self.optim.state_dict(),
                    "pi_optimizer": self.pi_optim.state_dict(),
                    "glob_pi_optimizer": self.glob_pi_optim.state_dict(),
                    "scaler": self.scaler.state_dict(),
                }
            )
        torch.save(checkpoint, fp)



    def _move_optimizer_state_to_param_device(self, optimizer):
        """Ensure loaded optimizer state matches current parameter devices."""
        for group in optimizer.param_groups:
            for param in group.get("params", []):
                state = optimizer.state.get(param, None)
                if not state:
                    continue
                for key, value in list(state.items()):
                    if not torch.is_tensor(value):
                        continue
                    target_dtype = value.dtype
                    if value.is_floating_point() and key in {
                        "exp_avg",
                        "exp_avg_sq",
                        "max_exp_avg_sq",
                    }:
                        target_dtype = param.dtype
                    state[key] = value.to(
                        device=param.device,
                        dtype=target_dtype,
                        non_blocking=True,
                    )

    def load_training_state(self, fp, load_optimizer=True):
        """
        Load model weights and optimizer state saved by save_training_state.
        """
        checkpoint = torch.load(fp, map_location=self.device, weights_only=False)
        state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
        state_dict = api_model_conversion(self.model.state_dict(), state_dict)
        self.model.load_state_dict(state_dict)

        self.optim_mode = checkpoint.get("optim_mode", self.optim_mode)
        old_global_teacher = checkpoint.get("old_global_teacher", None)
        if old_global_teacher is None:
            self._old_global_teacher = None
        else:
            self._old_global_teacher = deepcopy(self.model).eval()
            teacher_state = api_model_conversion(
                self._old_global_teacher.state_dict(), old_global_teacher
            )
            self._old_global_teacher.load_state_dict(teacher_state)
            for param in self._old_global_teacher.parameters():
                param.requires_grad_(False)

        if load_optimizer:
            if "optimizer" in checkpoint:
                self.optim.load_state_dict(checkpoint["optimizer"])
            if "pi_optimizer" in checkpoint:
                self.pi_optim.load_state_dict(checkpoint["pi_optimizer"])
            if "glob_pi_optimizer" in checkpoint:
                self.glob_pi_optim.load_state_dict(checkpoint["glob_pi_optimizer"])
            if "scaler" in checkpoint:
                self.scaler.load_state_dict(checkpoint["scaler"])
            self._move_optimizer_state_to_param_device(self.optim)
            self._move_optimizer_state_to_param_device(self.pi_optim)
            self._move_optimizer_state_to_param_device(self.glob_pi_optim)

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
    def act(self, obs, t0=False, eval_mode=False, task=None, mode="online", force_policy=False):
        """
        Select an action by planning in the latent space of the world model.

        Args:
                obs (torch.Tensor): Observation from the environment.
                t0 (bool): Whether this is the first observation in the episode.
                eval_mode (bool): Whether to use the mean of the action distribution.
                task (int): Task index (only used for multi-task experiments).
                force_policy (bool): If True, bypass MPC and use policy net directly.

        Returns:
                torch.Tensor: Action to take in the environment.
        """
        if mode == "online":
            obs = obs.to(self.device, non_blocking=True).unsqueeze(0)
            if task is not None:
                task = torch.tensor([task], device=self.device)
            # In online training, we use MPC for action selection
            if self.cfg.mpc and not force_policy:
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
            if self.cfg.mpc and not force_policy:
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

    def update_pi(self, zs, task, obs=None, current_task=None):
        """
        Update policy using a sequence of latent states.

        Args:
                zs (torch.Tensor): Sequence of latent states.
                task (torch.Tensor): Task index (only used for multi-task experiments).

        Returns:
                float: Loss of the policy update.
        """
        action, pi_info = self.model.pi(zs, task)
        qs = self.model.Q(zs, action, task, return_type="avg", detach=True)

        self.scale.update(
            qs[0],task
        )  # scale Q values according to tasks, use only real data
        qs = self.scale(qs,task)

        rho = torch.pow(self.cfg.rho, torch.arange(len(qs), device=self.device))
        pi_maxq_loss = (
            -(self.cfg.entropy_coef * pi_info["scaled_entropy"] + qs).mean(dim=(1, 2))
            * rho
        ).mean()

        pi_bc_current_weighted = pi_maxq_loss.new_zeros(())
        pi_bc_old_weighted = pi_maxq_loss.new_zeros(())
        if (
            self.optim_mode == "glob"
            and getattr(self.cfg, "global_bc_enable", False)
            and task is not None
            and current_task is not None
        ):
            current_task = int(current_task)
            old_mode = self.model.pi_mode
            curr_mask = task == current_task
            old_mask = task < current_task

            if curr_mask.any():
                with torch.no_grad():
                    self.model.set_pi_mode("single")
                    _, curr_teacher_info = self.model.pi(zs[:, curr_mask], task[curr_mask])
                    self.model.set_pi_mode(old_mode)
                curr_loss = F.mse_loss(
                    pi_info["mean"][:, curr_mask], curr_teacher_info["mean"].detach()
                )
                pi_bc_current_weighted = (
                    getattr(self.cfg, "global_bc_current_coef", 0.0) * curr_loss
                )

            old_teacher = getattr(self, "_old_global_teacher", None)
            if old_mask.any() and old_teacher is not None and obs is not None:
                with torch.no_grad():
                    old_teacher.set_pi_mode("glob")
                    old_obs = obs[:, old_mask]
                    old_task = task[old_mask]
                    if old_obs.shape[-1] == self.cfg.latent_dim:
                        old_zs = old_obs
                    else:
                        old_zs = old_teacher.encode(old_obs, old_task)
                    _, old_teacher_info = old_teacher.pi(old_zs, old_task)
                old_loss = F.mse_loss(
                    pi_info["mean"][:, old_mask], old_teacher_info["mean"].detach()
                )
                pi_bc_old_weighted = (
                    getattr(self.cfg, "global_bc_old_coef", 0.0) * old_loss
                )
            self.model.set_pi_mode(old_mode)

        pi_loss = pi_maxq_loss + pi_bc_current_weighted + pi_bc_old_weighted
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
                "pi_maxq_loss": pi_maxq_loss,
                "pi_bc_current_weighted": pi_bc_current_weighted,
                "pi_bc_old_weighted": pi_bc_old_weighted,
                "pi_grad_norm": pi_grad_norm,
                "pi_entropy": pi_info["entropy"],
                "pi_scale": self.scale.value,
            }
        )
        return info
