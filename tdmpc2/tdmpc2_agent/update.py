from contextlib import contextmanager
from typing import NamedTuple, Optional

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import autocast

from common import math


class TrainBatch(NamedTuple):
    obs: torch.Tensor
    action: torch.Tensor
    reward: torch.Tensor
    terminated: torch.Tensor
    task: Optional[torch.Tensor]


class TDMPC2UpdateMixin:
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
        )  # (Horizon, Batch, 1)

    def _sample_batch(self, buffer):
        return TrainBatch(*buffer.sample())

    def _slice_batch(self, batch, n):
        if n is None:
            return batch
        n = int(n)
        return TrainBatch(
            batch.obs[:, :n],
            batch.action[:, :n],
            batch.reward[:, :n],
            batch.terminated[:, :n],
            batch.task[:n] if batch.task is not None else None,
        )

    def _concat_batches(self, batches):
        batches = [batch for batch in batches if batch.obs.shape[1] > 0]
        if len(batches) == 0:
            raise ValueError("Cannot concatenate an empty list of training batches.")
        if len(batches) == 1:
            return batches[0]

        tasks = [batch.task for batch in batches]
        if any(task is None for task in tasks):
            if not all(task is None for task in tasks):
                raise ValueError(
                    "Cannot mix batches when only some of them carry task ids."
                )
            task = None
        else:
            task = torch.cat(tasks, dim=0)

        return TrainBatch(
            torch.cat([batch.obs for batch in batches], dim=1),
            torch.cat([batch.action for batch in batches], dim=1),
            torch.cat([batch.reward for batch in batches], dim=1),
            torch.cat([batch.terminated for batch in batches], dim=1),
            task,
        )

    def _mix_current_and_global_batch(self, buffer, buffer_glob, mode):
        batch = self._sample_batch(buffer)
        pi_batch_size = None
        if (
            mode not in {"dynamic_maintain", "dynamic_maintain_pi_replay"}
            or buffer_glob is None
        ):
            return batch, pi_batch_size

        batch_size = self.cfg.batch_size
        ratio_mix = getattr(self.cfg, "ratio_mix", 0.5)
        n_glob = max(0, min(batch_size, int(batch_size * ratio_mix)))
        n_curr = batch_size - n_glob

        # 当前任务样本放在前面。仅用当前任务更新策略时，_policy_update_info 按此前缀切片。
        parts = [self._slice_batch(batch, n_curr)]
        if n_glob > 0:
            parts.append(self._slice_batch(self._sample_batch(buffer_glob), n_glob))
        batch = self._concat_batches(parts)

        if mode == "dynamic_maintain" and not getattr(
            self.cfg, "dynamic_maintain_full_update", False
        ):
            pi_batch_size = n_curr
        return batch, pi_batch_size

    def _prepare_td_targets(self, obs, reward, terminated, task, input_is_latent=False):
        with torch.no_grad():
            if input_is_latent or obs.shape[-1] == self.cfg.latent_dim:
                next_z = obs[1:]
            else:
                next_z = self.model.encode(obs[1:], task)
            td_targets = self._td_target(next_z, reward, terminated, task)
        return next_z, td_targets

    def _rollout_latents(self, obs, action, next_z, task, input_is_latent=False):
        batch_size = action.shape[1]
        zs = torch.empty(
            self.cfg.horizon + 1,
            batch_size,
            self.cfg.latent_dim,
            device=self.device,
        )
        if input_is_latent or obs.shape[-1] == self.cfg.latent_dim:
            z = obs[0]
        else:
            z = self.model.encode(obs[0], task)
        zs[0] = z

        consistency_loss = 0
        for t, (_action, _next_z) in enumerate(zip(action.unbind(0), next_z.unbind(0))):
            z = self.model.next(z, _action, task)
            consistency_loss = (
                consistency_loss + F.mse_loss(z, _next_z) * self.cfg.rho**t
            )
            zs[t + 1] = z
        consistency_loss = consistency_loss / self.cfg.horizon
        return zs, consistency_loss

    def _weighted_reward_loss(self, reward_preds, reward, normalize=False):
        horizon = reward_preds.shape[0]
        rho = torch.pow(self.cfg.rho, torch.arange(horizon, device=self.device))
        reward_loss_all = math.soft_ce(
            reward_preds.flatten(0, 1),
            reward.flatten(0, 1),
            self.cfg,
        ).view(horizon, -1)
        reward_loss = (reward_loss_all.mean(dim=1) * rho).mean()
        if normalize:
            reward_loss = reward_loss / horizon
        return reward_loss

    def _weighted_value_loss(self, qs, td_targets, normalize=True):
        num_q, horizon, batch_size, _ = qs.shape
        rho = torch.pow(self.cfg.rho, torch.arange(horizon, device=self.device))
        target_flat = td_targets.unsqueeze(0).expand(
            num_q, horizon, batch_size, -1
        ).flatten(0, 2)
        value_loss_all = math.soft_ce(
            qs.flatten(0, 2),
            target_flat,
            self.cfg,
        ).view(num_q, horizon, -1)
        value_loss = (value_loss_all.mean(dim=(0, 2)) * rho).mean()
        if normalize:
            value_loss = value_loss / (horizon * num_q)
        return value_loss

    def _compute_prediction_losses(
        self,
        zs,
        action,
        reward,
        terminated,
        td_targets,
        task,
        consistency_loss,
        monitor_model_losses=False,
        normalize_reward_loss=False,
        normalize_value_loss=True,
        skip_value_loss=False,
    ):
        _zs = zs[:-1]
        qs = None if skip_value_loss else self.model.Q(_zs, action, task, return_type="all")

        if monitor_model_losses:
            with torch.no_grad():
                reward_preds = self.model.reward(_zs, action, task)
                reward_loss = self._weighted_reward_loss(
                    reward_preds, reward, normalize=normalize_reward_loss
                )
                termination_pred = (
                    self.model.termination(zs[1:], task, unnormalized=True)
                    if self.cfg.episodic
                    else None
                )
                termination_loss = (
                    F.binary_cross_entropy_with_logits(termination_pred, terminated)
                    if self.cfg.episodic
                    else 0.0
                )
        else:
            reward_preds = self.model.reward(_zs, action, task)
            reward_loss = self._weighted_reward_loss(
                reward_preds, reward, normalize=normalize_reward_loss
            )
            termination_pred = (
                self.model.termination(zs[1:], task, unnormalized=True)
                if self.cfg.episodic
                else None
            )
            termination_loss = (
                F.binary_cross_entropy_with_logits(termination_pred, terminated)
                if self.cfg.episodic
                else 0.0
            )

        if not self.cfg.episodic:
            termination_pred = consistency_loss.new_zeros(())
            termination_loss = consistency_loss.new_zeros(())

        if skip_value_loss:
            value_loss = consistency_loss.new_zeros(())
        else:
            value_loss = self._weighted_value_loss(
                qs, td_targets, normalize=normalize_value_loss
            )
        return {
            "consistency_loss": consistency_loss,
            "reward_loss": reward_loss,
            "value_loss": value_loss,
            "termination_loss": termination_loss,
            "termination_pred": termination_pred,
        }

    def _total_prediction_loss(self, losses, value_only=False, skip_value_loss=False):
        if value_only:
            return self.cfg.value_coef * losses["value_loss"]
        total_loss = (
            self.cfg.consistency_coef * losses["consistency_loss"]
            + self.cfg.reward_coef * losses["reward_loss"]
            + self.cfg.termination_coef * losses["termination_loss"]
        )
        if not skip_value_loss:
            total_loss = total_loss + self.cfg.value_coef * losses["value_loss"]
        return total_loss

    def _loss_forward(
        self,
        obs,
        action,
        reward,
        terminated,
        task=None,
        input_is_latent=False,
        rollout_no_grad=False,
        value_only=False,
        normalize_reward_loss=False,
        normalize_value_loss=True,
        skip_value_loss=False,
    ):
        if skip_value_loss:
            if input_is_latent or obs.shape[-1] == self.cfg.latent_dim:
                next_z = obs[1:]
            else:
                with torch.no_grad():
                    next_z = self.model.encode(obs[1:], task)
            td_targets = None
        else:
            next_z, td_targets = self._prepare_td_targets(
                obs, reward, terminated, task, input_is_latent=input_is_latent
            )
        if rollout_no_grad:
            with torch.no_grad():
                zs, consistency_loss = self._rollout_latents(
                    obs,
                    action,
                    next_z,
                    task,
                    input_is_latent=input_is_latent,
                )
        else:
            zs, consistency_loss = self._rollout_latents(
                obs,
                action,
                next_z,
                task,
                input_is_latent=input_is_latent,
            )
        losses = self._compute_prediction_losses(
            zs,
            action,
            reward,
            terminated,
            td_targets,
            task,
            consistency_loss,
            monitor_model_losses=value_only,
            normalize_reward_loss=normalize_reward_loss,
            normalize_value_loss=normalize_value_loss,
            skip_value_loss=skip_value_loss,
        )
        total_loss = self._total_prediction_loss(
            losses, value_only=value_only, skip_value_loss=skip_value_loss
        )
        return (
            total_loss,
            losses["consistency_loss"],
            losses["reward_loss"],
            losses["value_loss"],
            losses["termination_loss"],
            losses["termination_pred"],
            zs,
        )

    def _get_loss_forward(self):
        compiled = getattr(self, "_compiled_loss_forward", None)
        if compiled is None:
            compiled = torch.compile(
                self._loss_forward,
                mode="reduce-overhead",
                fullgraph=False,
                dynamic=False,
            )
            self._compiled_loss_forward = compiled
        return compiled

    def _apply_model_update(self, total_loss, current_task=None):
        self.scaler.scale(total_loss).backward()
        self.scaler.unscale_(self.optim)
        self._mask_head_task_emb_grad_and_state(current_task)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg.grad_clip_norm
        )
        self.scaler.step(self.optim)
        self.scaler.update()
        self.optim.zero_grad(set_to_none=True)
        return grad_norm

    def _policy_update_info(self, zs, task, obs=None, pi_batch_size=None, current_task=None):
        zs_pi = zs.detach()
        obs_pi = obs
        task_pi = task
        if pi_batch_size is not None:
            zs_pi = zs_pi[:, :pi_batch_size]
            if obs_pi is not None:
                obs_pi = obs_pi[:, :pi_batch_size]
            if task_pi is not None:
                task_pi = task_pi[:pi_batch_size]
        return self.update_pi(zs_pi, task_pi, obs=obs_pi, current_task=current_task)

    def _train_info(
        self,
        losses,
        total_loss,
        grad_norm=None,
        terminated=None,
        pi_info=None,
        include_termination_stats=False,
    ):
        info_dict = {
            "consistency_loss": losses["consistency_loss"],
            "reward_loss": losses["reward_loss"],
            "value_loss": losses["value_loss"],
            "termination_loss": losses["termination_loss"],
            "total_loss": total_loss,
        }
        if grad_norm is not None:
            info_dict["grad_norm"] = grad_norm

        info = TensorDict(info_dict)
        termination_pred = losses.get("termination_pred", None)
        if (
            include_termination_stats
            and self.cfg.episodic
            and termination_pred is not None
            and terminated is not None
        ):
            info.update(
                math.termination_statistics(
                    torch.sigmoid(termination_pred[-1]), terminated[-1]
                )
            )
        if pi_info is not None:
            info.update(pi_info)
        return info.detach().mean()

    def _frozen_virtual_modules(self):
        modules = [self.model._encoder, self.model._dynamics, self.model._reward]
        if self.cfg.episodic:
            modules.append(self.model._termination)
        for module_name in ("_task_emb", "_task_emb_model", "_task_emb_head"):
            module = getattr(self.model, module_name, None)
            if module is not None:
                modules.append(module)
        return modules

    @contextmanager
    def _temporarily_freeze(self, modules):
        states = []
        for module in modules:
            for param in module.parameters():
                states.append((param, param.requires_grad))
                param.requires_grad = False
        try:
            yield
        finally:
            for param, requires_grad in states:
                param.requires_grad = requires_grad

    def _run_tdmpc_update(
        self,
        obs,
        action,
        reward,
        terminated,
        task=None,
        pi_batch_size=None,
        current_task=None,
        input_is_latent=False,
        freeze_model=False,
        rollout_no_grad=False,
        value_only=False,
        update_policy=True,
        include_grad_norm=True,
        include_termination_stats=True,
        normalize_reward_loss=False,
        normalize_value_loss=True,
        skip_value_loss=False,
        loss_coef=1.0,
    ):
        head_task_emb_snapshot = self._snapshot_frozen_head_task_emb(current_task)
        self.optim.zero_grad(set_to_none=True)

        self.model.train()
        frozen_modules = self._frozen_virtual_modules() if freeze_model else []
        with self._temporarily_freeze(frozen_modules):
            with autocast(device_type=self.device.type):
                use_virtual_loss = (
                    freeze_model
                    and rollout_no_grad
                    and value_only
                    and not normalize_reward_loss
                    and not normalize_value_loss
                )
                use_update_loss = (
                    not freeze_model
                    and not rollout_no_grad
                    and not value_only
                    and not normalize_reward_loss
                    and normalize_value_loss
                    and not skip_value_loss
                )
                compile_loss = bool(
                    getattr(self.cfg, "compile", False)
                    and (use_virtual_loss or use_update_loss)
                )
                loss_forward = (
                    self._get_loss_forward() if compile_loss else self._loss_forward
                )
                loss_tuple = loss_forward(
                    obs,
                    action,
                    reward,
                    terminated,
                    task=task,
                    input_is_latent=input_is_latent,
                    rollout_no_grad=rollout_no_grad,
                    value_only=value_only,
                    normalize_reward_loss=normalize_reward_loss,
                    normalize_value_loss=normalize_value_loss,
                    skip_value_loss=skip_value_loss,
                )
                (
                    total_loss,
                    consistency_loss,
                    reward_loss,
                    value_loss,
                    termination_loss,
                    termination_pred,
                    zs,
                ) = loss_tuple
                losses = {
                    "consistency_loss": consistency_loss,
                    "reward_loss": reward_loss,
                    "value_loss": value_loss,
                    "termination_loss": termination_loss,
                    "termination_pred": termination_pred,
                }

            total_loss = total_loss * float(loss_coef)
            grad_norm = self._apply_model_update(total_loss, current_task=current_task)
            self._restore_frozen_head_task_emb(head_task_emb_snapshot)

            pi_info = None
            if update_policy:
                pi_info = self._policy_update_info(
                    zs,
                    task,
                    obs=obs,
                    pi_batch_size=pi_batch_size,
                    current_task=current_task,
                )
                self._restore_frozen_head_task_emb(head_task_emb_snapshot)
                self.optim.zero_grad(set_to_none=True)

            self.model.soft_update_target_Q()

        self.model.eval()
        return self._train_info(
            losses,
            total_loss,
            grad_norm=grad_norm if include_grad_norm else None,
            terminated=terminated,
            pi_info=pi_info,
            include_termination_stats=include_termination_stats,
        )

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
        return self._run_tdmpc_update(
            obs,
            action,
            reward,
            terminated,
            task=task,
            pi_batch_size=pi_batch_size,
            current_task=current_task,
            normalize_value_loss=True,
        )


    def _virtual_update(
        self,
        obs_z,
        action,
        reward,
        terminated,
        task=None,
        current_task=None,
        input_is_latent=None,
        global_update_mode="value_policy_only",
    ):
        if input_is_latent is None:
            input_is_latent = obs_z.shape[-1] == self.cfg.latent_dim

        if global_update_mode not in {"value_policy_only", "full_model_policy"}:
            raise ValueError(f"Unknown global_update_mode: {global_update_mode}")

        if global_update_mode == "full_model_policy":
            return self._run_tdmpc_update(
                obs_z,
                action,
                reward,
                terminated,
                task=task,
                input_is_latent=input_is_latent,
                current_task=current_task,
                include_termination_stats=False,
                normalize_value_loss=True,
            )

        return self._run_tdmpc_update(
            obs_z,
            action,
            reward,
            terminated,
            task=task,
            input_is_latent=input_is_latent,
            current_task=current_task,
            freeze_model=True,
            rollout_no_grad=True,
            value_only=True,
            include_grad_norm=False,
            include_termination_stats=False,
            normalize_value_loss=False,
        )

    def virtual_update_mixed(
        self,
        buffer_current,
        buffer_global=None,
        current_ratio=0.5,
        current_task=None,
        global_update_mode="value_policy_only",
    ):
        torch.compiler.cudagraph_mark_step_begin()
        batch_size = int(self.cfg.batch_size)
        use_global = (
            buffer_global is not None
            and getattr(buffer_global, "num_eps", 0) > 0
            and current_ratio < 1.0
        )
        if not use_global:
            batch = self._sample_batch(buffer_current)
        else:
            n_current = max(0, min(batch_size, int(batch_size * current_ratio)))
            n_global = batch_size - n_current
            parts = []
            if n_current > 0:
                parts.append(
                    self._slice_batch(self._sample_batch(buffer_current), n_current)
                )
            if n_global > 0:
                parts.append(
                    self._slice_batch(self._sample_batch(buffer_global), n_global)
                )
            batch = self._concat_batches(parts)

        kwargs = {}
        if batch.task is not None:
            kwargs["task"] = batch.task
        return self._virtual_update(
            batch.obs,
            batch.action,
            batch.reward,
            batch.terminated,
            current_task=current_task,
            global_update_mode=global_update_mode,
            **kwargs,
        )

    def update(self, buffer, buffer_glob=None, mode="basic", current_task=None):
        """
        Main update function. Corresponds to one iteration of model learning.

        Args:
                buffer (common.buffer.Buffer): Replay buffer.

        Returns:
                dict: Dictionary of training statistics.
        """
        torch.compiler.cudagraph_mark_step_begin()
        batch, pi_batch_size = self._mix_current_and_global_batch(
            buffer, buffer_glob, mode
        )

        kwargs = {}
        if batch.task is not None:
            kwargs["task"] = batch.task
        if pi_batch_size is not None:
            kwargs["pi_batch_size"] = pi_batch_size
        if current_task is not None:
            kwargs["current_task"] = current_task

        return self._update(
            batch.obs, batch.action, batch.reward, batch.terminated, **kwargs
        )

    def update_current_with_model_replay(
        self,
        buffer,
        buffer_glob=None,
        current_task=None,
        replay_coef=None,
    ):
        """Update current-task value/policy, then replay only world-model losses."""
        info = self.update(buffer, mode="basic", current_task=current_task)
        if buffer_glob is None or getattr(buffer_glob, "num_eps", 0) <= 0:
            return info

        torch.compiler.cudagraph_mark_step_begin()
        batch = self._sample_batch(buffer_glob)
        kwargs = {}
        if batch.task is not None:
            kwargs["task"] = batch.task
        if current_task is not None:
            kwargs["current_task"] = current_task
        coef = (
            getattr(self.cfg, "single_model_replay_coef", 1.0)
            if replay_coef is None
            else replay_coef
        )
        replay_info = self._run_tdmpc_update(
            batch.obs,
            batch.action,
            batch.reward,
            batch.terminated,
            update_policy=False,
            skip_value_loss=True,
            loss_coef=float(coef),
            include_termination_stats=False,
            **kwargs,
        )
        for key, value in replay_info.items():
            info[f"model_replay_{key}"] = value
        return info

    def virtual_update(
        self,
        buffer,
        current_task=None,
        global_update_mode="value_policy_only",
    ):
        """
        Update global policy/Q from the real global replay buffer.

        Args:
                buffer (common.buffer.Buffer): Global replay buffer.
        Returns:
                dict: Dictionary of training statistics.
        """
        torch.compiler.cudagraph_mark_step_begin()
        batch = self._sample_batch(buffer)

        kwargs = {}
        if batch.task is not None:
            kwargs["task"] = batch.task
        return self._virtual_update(
            batch.obs,
            batch.action,
            batch.reward,
            batch.terminated,
            current_task=current_task,
            global_update_mode=global_update_mode,
            **kwargs,
        )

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
        return self._run_tdmpc_update(
            obs,
            action,
            reward,
            terminated,
            task=task,
            update_policy=False,
            normalize_value_loss=False,
        )
