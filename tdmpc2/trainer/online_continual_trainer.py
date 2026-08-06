import csv
import gc
import json
import os
from copy import deepcopy
from pathlib import Path
from time import time

import numpy as np
import torch
from tensordict.tensordict import TensorDict

from common.buffer import Buffer, process_buffer_file

from trainer.continual_trainer import (
    ContinualBufferLoadingMixin,
    ContinualReplayMixin,
)
from trainer.base import Trainer


class OnlineContinualTrainer(
    ContinualBufferLoadingMixin, ContinualReplayMixin, Trainer
):
    """Trainer class for multi-task offline TD-MPC2 training."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._step_1 = 0  # single policy all steps
        self._step_2 = 0  # global policy all steps
        self._cl_total_steps = 0  # continual-learning global step for offline eval logs
        self._curr_step = 0
        self._curr_task_idx = 0
        self._ep_idx_1 = 0  # single buffer episode idx
        self._ep_idx_2 = 0  # global buffer episode idx
        self.task_num = len(self.cfg.tasks)
        self._start_time = time()
        self.tasks = self.cfg.tasks
        self._eval_seen_tasks_in_single = (
            False  # when True, eval(mode="single") runs on seen tasks
        )
        self._single_pi_replay_with_glob = False  # when True, single-stage dynamic maintain also updates pi with mixed replay

        self.num_samplers = self.cfg.num_samplers  # 假设 cfg.num_samplers 已定义

        self.device = torch.device("cuda:0")

        # todo: change agent to true agent with limited interation nums
        if getattr(self.cfg, "with_agent", False):
            assert os.path.exists(
                self.cfg.agent_path
            ), f"Checkpoint {self.cfg.agent_path} not found! Must be a valid filepath."
            self.agent.load_adapted_net(self.cfg.agent_path)

        if getattr(self.cfg, "use_glob_buffer", False):
            replay_transfer_strategy, replay_transfer_num = self._get_replay_transfer_cfg()
            print(
                "Replay transfer config: "
                f"strategy={replay_transfer_strategy}, "
                f"num_episodes={replay_transfer_num}"
            )
        else:
            print("Global replay transfer disabled.")

        self._init_buffer()

    def _is_single_policy_global_replay(self):
        exp = getattr(
            self,
            "curr_exp",
            getattr(self.cfg, "continual_learning_exp", "complete"),
        )
        return exp in {"single_policy_global_replay", "one_policy_global_replay"}

    def common_metrics(self, mode="curr"):
        """Return a dictionary of current metrics."""
        elapsed_time = time() - self._start_time

        step_map = {
            "curr": self._curr_step,
            "single_all": self._step_1,
            "glob_all": self._step_2,
        }

        ep_map = {
            "curr": self._ep_idx_1,
            "single_all": self._ep_idx_1,
            "glob_all": self._ep_idx_2,
        }

        if mode not in step_map:
            raise ValueError(f"Unknown common_metricsmode: {mode}")

        return_step = step_map[mode]
        return_ep_idx = ep_map[mode]

        if mode == "curr":
            return dict(
                step=return_step,
            )
        else:
            return dict(
                step=return_step,
                episode=return_ep_idx,
                elapsed_time=elapsed_time,
                steps_per_second=return_step / elapsed_time,
            )

    def all_eval_metrics(self):
        """Return metrics for unified all-eval x-axis across task training."""
        elapsed_time = time() - self._start_time
        active_idx = min(self._curr_task_idx, len(self.tasks) - 1)
        all_eval_step = active_idx * int(self.cfg.s_steps) + self._curr_step
        return dict(
            step=all_eval_step,
            episode=self._ep_idx_1,
            elapsed_time=elapsed_time,
            steps_per_second=all_eval_step / elapsed_time if elapsed_time > 0 else 0.0,
        )

    def _all_eval_enabled(self):
        return bool(getattr(self.cfg, "all_eval_enable", False))

    def _log_all_eval(self):
        if not self._all_eval_enabled():
            return
        eval_metrics = self.eval(mode="glob")
        eval_metrics.update(self.all_eval_metrics())
        self.logger.log(eval_metrics, "all_eval")
        self._record_continual_eval_snapshot(eval_metrics, phase="all_eval")

    def _eval(self, tasks, force_policy=False, avg_seen_only=False):
        results = dict()
        all_rewards, all_successes = [], []
        seen_rewards, seen_successes = [], []
        for t_idx, task_name in enumerate(tasks):
            if len(tasks) == 1:
                t_idx = self._curr_task_idx
            ep_rewards, ep_successes = [], []
            for _ in range(self.cfg.eval_episodes):
                obs, done, ep_reward, ep_success, t = (
                    self.env.reset(t_idx),
                    False,
                    0,
                    0.0,
                    0,
                )
                while not done:
                    torch.compiler.cudagraph_mark_step_begin()
                    action = self.agent.act(
                        obs,
                        t0=t == 0,
                        eval_mode=True,
                        task=t_idx,
                        mode="online",
                        force_policy=force_policy,
                    )
                    obs, reward, done, info = self.env.step(action)
                    ep_reward += reward
                    ep_success = max(ep_success, float(info.get("success", 0.0)))
                    t += 1
                ep_rewards.append(ep_reward)
                ep_successes.append(ep_success)

            task_reward = np.nanmean(ep_rewards)
            task_success = np.nanmean(ep_successes)
            all_rewards.append(task_reward)
            all_successes.append(task_success)
            if not avg_seen_only or t_idx <= self._curr_task_idx:
                seen_rewards.append(task_reward)
                seen_successes.append(task_success)

            # Unique keys avoid collisions in CW20 where task names can repeat.
            results[f"episode_reward_t{t_idx}+{task_name}"] = task_reward
            results[f"episode_success_t{t_idx}+{task_name}"] = task_success

        avg_rewards = seen_rewards if avg_seen_only else all_rewards
        avg_successes = seen_successes if avg_seen_only else all_successes
        if len(tasks) > 1 and len(avg_rewards) > 0:
            results.update(
                {
                    "episode_reward_avg": np.nanmean(avg_rewards),
                    "episode_success_avg": np.nanmean(avg_successes),
                }
            )

        return results

    def eval(self, mode="single", force_policy=False):
        """Evaluate a TD-MPC2 agent."""
        addi_task_num = 1 if self._curr_task_idx == len(self.tasks) - 1 else 2
        curr_idx = min(self._curr_task_idx, len(self.tasks) - 1)

        single_tasks = [self.tasks[curr_idx]]
        if mode == "single" and self._eval_seen_tasks_in_single:
            single_tasks = self.tasks[: curr_idx + 1]
        mode_map = {
            "single": single_tasks,
            "glob": self.tasks[: self._curr_task_idx + addi_task_num],
            "all": self.tasks,
        }

        if mode not in mode_map:
            raise ValueError(f"Unknown eval mode: {mode}")

        return self._eval(
            mode_map[mode],
            force_policy=force_policy,
            avg_seen_only=mode == "glob",
        )

    def _record_continual_eval_snapshot(self, eval_metrics, phase, active_env=None):
        """Store eval snapshots for post-hoc continual metrics (AP/FGT/nFWT)."""
        if not hasattr(self.logger, "log_continual_eval_snapshot"):
            return
        if active_env is None:
            active_env = min(self._curr_task_idx, len(self.tasks) - 1)
        self.logger.log_continual_eval_snapshot(
            eval_metrics=eval_metrics,
            x=self._cl_total_steps,
            active_env=active_env,
            phase=phase,
            tasks=self.tasks,
        )

    def _reset_networks(self, mode="single"):
        if mode == "single":
            self.agent.model.set_pi_mode("single")
            if (
                getattr(self.agent.model, "dual_q_network", False)
                and getattr(self.cfg, "single_q_init", "copy_global") == "copy_global"
            ):
                self.agent.model.copy_global_q_to_single()
                if hasattr(self.agent, "reset_q_optim_state"):
                    self.agent.reset_q_optim_state("single")
            elif getattr(self.cfg, "single_q_init", "copy_global") == "reset":
                self.agent.model.reset_q_network()
                if hasattr(self.agent, "reset_q_optim_state"):
                    self.agent.reset_q_optim_state("single")
            self.agent.model.reset_pi_network()
            self.agent.reset_pi_optim(mode="single")
        elif mode == "glob":
            self.agent.model.set_pi_mode("glob")
            if getattr(self.cfg, "global_policy_init", "carry_over") == "reset":
                self.agent.model.reset_pi_network()
            self.agent.reset_pi_optim(mode="glob")
        elif mode == "all":
            self.agent = self.agent.__class__(self.cfg)

    def _transfer_current_buffer_to_global(self, task_idx):
        old_pi_mode = getattr(self.agent.model, "pi_mode", "single")
        use_single_scoring = bool(
            getattr(self.agent.model, "dual_q_network", False)
            and getattr(self.cfg, "replay_transfer_use_single_q", True)
        )
        if use_single_scoring:
            self.agent.model.set_pi_mode("single")
        try:
            self._reset_buffer(task_idx)
        finally:
            if use_single_scoring:
                self.agent.model.set_pi_mode(old_pi_mode)

    def to_td(self, obs, action=None, reward=None, terminated=None, task=None):
        """Creates a TensorDict for a new episode."""
        if isinstance(obs, dict):
            obs = TensorDict(obs, batch_size=(), device=self.device)
        else:
            obs = obs.unsqueeze(0).to(self.device, non_blocking=True)

        if action is None:
            # 使用 torch.full 而不是 full_like 配合 cpu 变量，直接在 GPU 上创建
            action = torch.full(
                self.env.action_space.shape, float("nan"), device=self.device
            )
        else:
            action = action.to(self.device, non_blocking=True)

        if reward is None:
            reward = torch.tensor(float("nan"), device=self.device)
        elif not isinstance(reward, torch.Tensor):
            reward = torch.tensor(reward, dtype=torch.float32, device=self.device)
        else:
            reward = reward.to(self.device, non_blocking=True)

        if terminated is None:
            terminated = torch.tensor(float("nan"), device=self.device)
        elif not isinstance(terminated, torch.Tensor):
            terminated = torch.tensor(
                terminated, dtype=torch.float32, device=self.device
            )
        else:
            terminated = terminated.to(self.device, non_blocking=True)

        if task is None:
            task = torch.tensor(0, dtype=torch.long, device=self.device)
        elif not isinstance(task, torch.Tensor):
            task = torch.tensor(task, dtype=torch.long, device=self.device)
        else:
            task = task.to(self.device, non_blocking=True)

        td = TensorDict(
            obs=obs,
            action=action.unsqueeze(0),
            reward=reward.unsqueeze(0),
            terminated=terminated.unsqueeze(0),
            task=task.unsqueeze(0),  # 将 task 加入 TensorDict
            batch_size=(1,),
            device=self.device,
        )
        return td

    def _single_seed_total_steps(self, task_idx=None):
        schedule = str(getattr(self.cfg, "single_seed_schedule", "mixed")).strip().lower()
        if schedule == "random_then_global":
            random_steps = int(getattr(self.cfg, "single_seed_random_steps", self.cfg.seed_steps))
            global_steps = int(getattr(self.cfg, "single_seed_global_steps", 0))
            if random_steps < 0 or global_steps < 0:
                raise ValueError(
                    "single_seed_random_steps and single_seed_global_steps must be non-negative."
                )
            return random_steps + global_steps
        return int(self.cfg.seed_steps)

    def _act_with_global_seed_policy(self, obs, task_idx):
        old_pi_mode = self.agent.model.pi_mode
        self.agent.model.set_pi_mode("glob")
        action = self.agent.act(
            obs,
            t0=len(self._tds) == 1,
            eval_mode=False,
            task=task_idx,
            mode="online",
        )
        self.agent.model.set_pi_mode(old_pi_mode)
        return action

    def _single_seed_action(self, obs, task_idx):
        schedule = str(getattr(self.cfg, "single_seed_schedule", "mixed")).strip().lower()
        if schedule == "random_then_global":
            random_steps = int(getattr(self.cfg, "single_seed_random_steps", self.cfg.seed_steps))
            global_steps = int(getattr(self.cfg, "single_seed_global_steps", 0))
            if self._curr_step < random_steps:
                return self.env.rand_act()
            if self._curr_step < random_steps + global_steps:
                if getattr(self.cfg, "single_seed_use_global_policy", False) and task_idx > 0:
                    if self._is_single_policy_global_replay():
                        return self.agent.act(
                            obs,
                            t0=len(self._tds) == 1,
                            eval_mode=False,
                            task=task_idx,
                            mode="online",
                        )
                    return self._act_with_global_seed_policy(obs, task_idx)
                return self.env.rand_act()
            raise RuntimeError("_single_seed_action called after seed schedule finished.")

        use_global_seed = (
            getattr(self.cfg, "single_seed_use_global_policy", False)
            and task_idx > 0
            and np.random.rand() < getattr(self.cfg, "single_seed_global_ratio", 0.3)
        )
        if use_global_seed:
            return self._act_with_global_seed_policy(obs, task_idx)
        return self.env.rand_act()

    def _train_single(self, task, task_idx):
        """Train a TD-MPC2 agent."""

        (
            train_metrics_single,
            train_metrics_all,
            # dynamic_maintain_metrics,
            done,
            eval_next,
        ) = ({}, {}, True, False)
        while self._curr_step < self.cfg.s_steps:  # the interation steps

            # Evaluate agent periodically
            if (
                self._curr_step % self.cfg.s_eval_freq == 0 and self._curr_step > 0
            ) or (self._curr_step == 0 and getattr(self.cfg, "s_eval_at_first", True)):
                eval_next = True

            # Reset environment
            if done:
                if eval_next:

                    eval_metrics = self.eval(mode="single")
                    eval_metrics.update(self.common_metrics("curr"))

                    self.logger.log(eval_metrics, "eval")
                    self._record_continual_eval_snapshot(
                        eval_metrics, phase="single_eval"
                    )
                    self._log_all_eval()
                    eval_next = False

                if self._curr_step > 0:
                    if info["terminated"] and not self.cfg.episodic:
                        raise ValueError(
                            "Termination detected but you are not in episodic mode. "
                            "Set `episodic=true` to enable support for terminations."
                        )
                    train_metrics_single.update(
                        {
                            f"episode_reward+{task}": torch.tensor(
                                [td["reward"] for td in self._tds[1:]]
                            ).sum(),
                            f"episode_success+{task}": self._ep_success,
                        }
                    )

                    train_metrics_single.update(self.common_metrics(mode="curr"))

                    train_metrics_all.update(
                        {
                            f"episode_reward": torch.tensor(
                                [td["reward"] for td in self._tds[1:]]
                            ).sum(),
                            f"episode_success": self._ep_success,
                            f"episode_length": len(self._tds),
                            f"episode_terminated": info["terminated"],
                        }
                    )

                    train_metrics_all.update(self.common_metrics(mode="single_all"))

                    self.logger.log(train_metrics_single, "train")
                    self.logger.log(train_metrics_all, "train")

                    self._ep_idx_1 = self.buffer.add(torch.cat(self._tds))

                obs = self.env.reset(task_idx)
                self._tds = [self.to_td(obs, task=task_idx)]
                self._ep_success = 0.0

            # Collect experience
            seed_total = self._single_seed_total_steps(task_idx)
            if self._curr_step >= seed_total:
                # If configured, prefer external SAC policy for collection
                action = self.agent.act(
                    obs, t0=len(self._tds) == 1, task=task_idx, mode="online"
                )
            else:
                action = self._single_seed_action(obs, task_idx)
            obs, reward, done, info = self.env.step(action)
            self._ep_success = max(self._ep_success, float(info.get("success", 0.0)))
            # create and store step to TensorDict by episode
            self._tds.append(
                self.to_td(obs, action, reward, info["terminated"], task=task_idx)
            )

            # Update agent
            if (
                self._curr_step >= seed_total
                and self._curr_step % getattr(self.cfg, "update_freq", 1) == 0
            ):
                if self._curr_step == seed_total:
                    num_updates = seed_total
                    print("Pretraining agent on seed data...")
                else:
                    num_updates = getattr(self.cfg, "update_steps", 1)
                for _ in range(num_updates):
                    if (
                        getattr(self.cfg, "use_dynamic_maintain", False)
                        and task_idx > 0
                    ):
                        if (
                            getattr(self.agent.model, "dual_q_network", False)
                            and getattr(
                                self.cfg,
                                "single_dynamic_model_replay_only",
                                False,
                            )
                        ):
                            _train_metrics = self.agent.update_current_with_model_replay(
                                self.buffer,
                                self.buffer_glob,
                                current_task=task_idx,
                            )
                        else:
                            update_mode = (
                                "dynamic_maintain_pi_replay"
                                if self._single_pi_replay_with_glob
                                else "dynamic_maintain"
                            )
                            _train_metrics = self.agent.update(
                                self.buffer,
                                self.buffer_glob,
                                mode=update_mode,
                                current_task=task_idx,
                            )
                    else:
                        _train_metrics = self.agent.update(
                            self.buffer,
                            mode="basic",
                            current_task=task_idx,
                        )
                    # if (
                    #     getattr(self.cfg, "use_dynamic_maintain", False)
                    #     and task_idx > 0
                    # ):
                    #     _dynamic_maintain_metrics = self.agent.update(
                    #         self.buffer_glob, mode="dynamic_maintain"
                    #     )
                # todo:
                train_metrics_all.update(_train_metrics)

                # if getattr(self.cfg, "use_dynamic_maintain", False) and task_idx > 0:
                #     dynamic_maintain_metrics.update(_dynamic_maintain_metrics)

            # Save checkpoint periodically, Save only when training single policy
            if (
                not getattr(self.cfg, "save_single_stage_checkpoint", False)
                and self._curr_step % self.cfg.save_checkpoint_steps == 0
                and self._step_1 > 0
            ):

                if self._curr_step == 0:
                    self.logger.save_checkpoint(
                        stage=self._step_1,
                        agent=self.agent,
                        buffer=self.buffer,
                        buffer_glob=(
                            self.buffer_glob if hasattr(self, "buffer_glob") else None
                        ),
                    )
                else:
                    self.logger.save_checkpoint(
                        stage=self._step_1, agent=self.agent, buffer=self.buffer
                    )

            self._step_1 += 1
            self._curr_step += 1
            self._cl_total_steps += 1

    def _train_global(self, curr_task_idx, buffer_current=None, buffer_global=None):

        train_metrics = {}
        glob_train_keys = (
            "consistency_loss",
            "reward_loss",
            "value_loss",
            "termination_loss",
            "total_loss",
            "grad_norm",
            "pi_loss",
            "pi_maxq_loss",
            "pi_bc_current_weighted",
            "pi_bc_old_weighted",
            "pi_grad_norm",
            "pi_entropy",
            "pi_scale",
        )

        while self._curr_step < self.cfg.glob_steps:  # the interation steps

            # Evaluate agent periodically

            if self._curr_step % self.cfg.glob_eval_freq == 0:
                if getattr(self.cfg, "glob_eval_mpc_policy", True):
                    eval_metrics = self.eval(mode="glob")
                    eval_metrics.update(self.common_metrics(mode="glob_all"))

                    self.logger.log(eval_metrics, "glob_eval")
                    self._record_continual_eval_snapshot(eval_metrics, phase="glob_eval")

                if getattr(self.cfg, "glob_eval_policy_only", False):
                    eval_metrics_policy = self.eval(mode="glob", force_policy=True)
                    eval_metrics_policy.update(self.common_metrics(mode="glob_all"))
                    self.logger.log(eval_metrics_policy, "glob_eval_policy_only")

            global_update_mode = str(
                getattr(self.cfg, "global_update_mode", "value_policy_only")
            ).strip().lower()
            if buffer_current is not None:
                _train_metrics = self.agent.virtual_update_mixed(
                    buffer_current,
                    buffer_global=buffer_global,
                    current_ratio=float(
                        getattr(self.cfg, "global_train_current_ratio", 0.5)
                    ),
                    current_task=curr_task_idx,
                    global_update_mode=global_update_mode,
                )
            else:
                _train_metrics = self.agent.virtual_update(
                    self.buffer_glob,
                    current_task=curr_task_idx,
                    global_update_mode=global_update_mode,
                )
            train_metrics.update(_train_metrics)

            self._step_2 += 1
            self._curr_step += 1
            self._cl_total_steps += 1

            glob_log_freq = getattr(self.cfg, "glob_log_freq", 100)
            if train_metrics and self._step_2 % glob_log_freq == 0:
                log_metrics = {
                    key: train_metrics[key]
                    for key in glob_train_keys
                    if key in train_metrics
                }
                log_metrics.update(self.common_metrics(mode="glob_all"))
                self.logger.log(log_metrics, "glob_train")

    def _checkpoint_meta_value(self, value):
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if torch.is_tensor(value):
            if value.numel() == 1:
                return value.item()
            return value.detach().cpu().tolist()
        if isinstance(value, (list, tuple)):
            return [self._checkpoint_meta_value(v) for v in value]
        if isinstance(value, dict):
            return {str(k): self._checkpoint_meta_value(v) for k, v in value.items()}
        if hasattr(value, "items"):
            return {str(k): self._checkpoint_meta_value(v) for k, v in value.items()}
        return str(value)

    def _metric_value(self, metrics, key, default=float("nan")):
        value = metrics.get(key, default)
        return self._checkpoint_meta_value(value)

    def _release_cuda_memory(self):
        gc.collect()
        if not torch.cuda.is_available():
            return
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except RuntimeError:
            pass

    def _single_task_baseline_csv_path(self):
        return self.logger._log_dir / getattr(
            self.cfg,
            "single_stage_baseline_csv",
            "original_tdmpc2_per_task.csv",
        )

    def _load_single_task_baseline_rows(self):
        path = self._single_task_baseline_csv_path()
        if not getattr(self.cfg, "resume", False) or not path.exists():
            return []
        with open(path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        print(f"Loaded {len(rows)} baseline rows from {path}")
        return rows

    def _save_single_task_baseline_csv(self, rows):
        if len(rows) == 0:
            return
        path = self._single_task_baseline_csv_path()
        fieldnames = [
            "task_idx",
            "task",
            "success",
            "return",
            "seed",
            "s_steps",
            "eval_episodes",
            "step_1",
            "episode",
        ]
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved single-task TD-MPC2 baseline CSV to {path}")

    def _save_single_task_baseline_checkpoint(self, task, task_idx, eval_metrics):
        if not getattr(self.cfg, "save_single_stage_checkpoint", False):
            return

        interval = int(getattr(self.cfg, "single_stage_checkpoint_interval", 2))
        if interval <= 0:
            raise ValueError("single_stage_checkpoint_interval must be positive.")
        if (task_idx + 1) % interval != 0:
            return

        stage = f"task_{task_idx + 1:02d}"
        success_key = f"episode_success_t{task_idx}+{task}"
        reward_key = f"episode_reward_t{task_idx}+{task}"
        meta = {
            "phase": "single_stage_reset_per_task_after_eval",
            "task_idx": int(task_idx),
            "task_name": str(task),
            "step_1": int(self._step_1),
            "step_2": int(self._step_2),
            "curr_step": int(self._curr_step),
            "cl_total_steps": int(self._cl_total_steps),
            "single_buffer_num_eps": int(self.buffer.num_eps)
            if hasattr(self, "buffer")
            else 0,
            "eval_success": self._metric_value(eval_metrics, success_key),
            "eval_return": self._metric_value(eval_metrics, reward_key),
        }
        cfg_keys = (
            "continual_learning_exp",
            "s_steps",
            "s_buffer_size",
            "batch_size",
            "update_freq",
            "update_steps",
            "eval_episodes",
            "s_eval_freq",
            "use_task_embedding",
            "task_emb_mode",
            "task_model_dim",
            "task_head_dim",
            "task_emb_update_mode",
            "single_seed_schedule",
            "single_seed_random_steps",
            "single_seed_global_steps",
            "single_seed_use_global_policy",
            "use_dynamic_maintain",
            "use_glob_buffer",
        )
        for key in cfg_keys:
            if hasattr(self.cfg, key):
                meta[key] = self._checkpoint_meta_value(getattr(self.cfg, key))

        self.logger.save_single_stage_checkpoint(
            stage=stage,
            agent=self.agent,
            buffer=self.buffer if hasattr(self, "buffer") else None,
            buffer_glob=None,
            meta=meta,
            save_optimizer=bool(getattr(self.cfg, "save_optimizer", True)),
        )

    def _maybe_save_single_stage_checkpoint(self, task, task_idx):
        if not getattr(self.cfg, "save_single_stage_checkpoint", False):
            return

        interval = int(getattr(self.cfg, "single_stage_checkpoint_interval", 2))
        if interval <= 0:
            raise ValueError("single_stage_checkpoint_interval must be positive.")
        if (task_idx + 1) % interval != 0:
            return

        stage = f"task_{task_idx + 1:02d}"
        meta = {
            "phase": "after_single_before_global_merge",
            "task_idx": int(task_idx),
            "task_name": str(task),
            "step_1": int(self._step_1),
            "step_2": int(self._step_2),
            "curr_step": int(self._curr_step),
            "cl_total_steps": int(self._cl_total_steps),
            "single_buffer_num_eps": int(self.buffer.num_eps)
            if hasattr(self, "buffer")
            else 0,
            "global_buffer_num_eps": int(self.buffer_glob.num_eps)
            if hasattr(self, "buffer_glob")
            else 0,
            "has_old_global_teacher": getattr(
                self.agent, "_old_global_teacher", None
            )
            is not None,
        }
        cfg_keys = (
            "replay_transfer_strategy",
            "replay_transfer_num_episodes",
            "replay_wm_score_weights",
            "single_seed_schedule",
            "single_seed_random_steps",
            "single_seed_global_steps",
            "global_policy_init",
            "global_bc_enable",
            "global_train_replay_mode",
            "global_train_current_ratio",
            "global_update_mode",
        )
        for key in cfg_keys:
            if hasattr(self.cfg, key):
                meta[key] = self._checkpoint_meta_value(getattr(self.cfg, key))

        self.logger.save_single_stage_checkpoint(
            stage=stage,
            agent=self.agent,
            buffer=self.buffer if hasattr(self, "buffer") else None,
            buffer_glob=self.buffer_glob if hasattr(self, "buffer_glob") else None,
            meta=meta,
            save_optimizer=bool(getattr(self.cfg, "save_optimizer", True)),
        )

    def train_complete(self):

        # tasks here have been set to names of continual tasks

        for task in self.tasks:

            print(
                f"Starting task {self._curr_task_idx} ({task}), training for {self.cfg.s_steps} iterations..."
            )

            if self._curr_task_idx > 0:
                if getattr(self.cfg, "global_bc_enable", False):
                    self.agent.snapshot_old_global_teacher()
                self._reset_networks("single")
            elif getattr(self.agent.model, "dual_q_network", False):
                self._reset_networks("single")

            self._curr_step = 0
            self._train_single(task, self._curr_task_idx)
            self._maybe_save_single_stage_checkpoint(task, self._curr_task_idx)

            self._reset_networks("glob")  # change to glob mode

            global_train_replay_mode = str(
                getattr(self.cfg, "global_train_replay_mode", "global_after_transfer")
            ).strip().lower()
            if global_train_replay_mode == "mixed_before_transfer":
                self._curr_step = 0
                self._train_global(
                    self._curr_task_idx,
                    buffer_current=self.buffer,
                    buffer_global=(
                        self.buffer_glob if hasattr(self, "buffer_glob") else None
                    ),
                )
                self._transfer_current_buffer_to_global(self._curr_task_idx)
            else:
                self._transfer_current_buffer_to_global(self._curr_task_idx)

                self._curr_step = 0
                self._train_global(self._curr_task_idx)

            if getattr(self.cfg, "global_bc_enable", False):
                self.agent.clear_old_global_teacher()

            self._curr_task_idx += 1

            # self.logger.log(final_eval_metrics, "eval")

        if getattr(self.cfg, "glob_eval_mpc_policy", True):
            final_eval_metrics = self.eval(mode="all")
            final_eval_metrics.update(self.common_metrics(mode="glob_all"))
            self.logger.log(final_eval_metrics, "glob_eval")
            self._record_continual_eval_snapshot(
                final_eval_metrics,
                phase="final_all_eval",
                active_env=len(self.tasks) - 1,
            )

        if getattr(self.cfg, "glob_eval_policy_only", False):
            final_eval_metrics_policy = self.eval(mode="all", force_policy=True)
            final_eval_metrics_policy.update(self.common_metrics(mode="glob_all"))
            self.logger.log(final_eval_metrics_policy, "glob_eval_policy_only")

        self.logger.finish(self.agent)

    def train_reset_per_task(self):

        for task in self.tasks:

            print(
                f"Starting task {self._curr_task_idx} ({task}), training for {self.cfg.s_steps} iterations..."
            )

            if self._curr_task_idx > 0:
                self._reset_networks("all")
                self._init_buffer()

            self._curr_step = 0
            self._train_single(task, self._curr_task_idx)

            self._curr_task_idx += 1

        final_eval_metrics = self.eval(mode="all")
        final_eval_metrics.update(self.common_metrics("single_all"))
        self.logger.log(final_eval_metrics, "eval")
        self._record_continual_eval_snapshot(
            final_eval_metrics,
            phase="final_all_eval",
            active_env=len(self.tasks) - 1,
        )

        self.logger.finish(self.agent)

    def train_single_stage_reset_per_task(self):
        """Train each task independently with the continual single-stage code path."""
        if getattr(self.cfg, "use_glob_buffer", False):
            raise ValueError(
                "single_stage_reset_per_task should set `use_glob_buffer=false`."
            )
        if getattr(self.cfg, "use_dynamic_maintain", False):
            raise ValueError(
                "single_stage_reset_per_task should set `use_dynamic_maintain=false`."
            )

        baseline_rows = self._load_single_task_baseline_rows()
        completed_task_ids = {
            int(row["task_idx"])
            for row in baseline_rows
            if str(row.get("task_idx", "")).isdigit()
        }
        while self._curr_task_idx in completed_task_ids:
            self._curr_task_idx += 1
        if baseline_rows:
            last_step = max(
                int(float(row.get("step_1", 0) or 0))
                for row in baseline_rows
            )
            self._step_1 = max(self._step_1, last_step)
            self._cl_total_steps = max(self._cl_total_steps, last_step)

        while self._curr_task_idx < len(self.tasks):
            task = self.tasks[self._curr_task_idx]
            print(
                f"Starting independent single-stage task {self._curr_task_idx} ({task}), "
                f"training for {self.cfg.s_steps} iterations..."
            )

            if self._curr_task_idx > 0:
                self._reset_networks("all")
                self._init_buffer()
                self._release_cuda_memory()

            self.agent.model.set_pi_mode("single")
            self.agent.optim_mode = "single"
            self._curr_step = 0
            self._train_single(task, self._curr_task_idx)

            eval_metrics = self.eval(mode="single")
            eval_metrics.update(self.common_metrics("single_all"))
            self.logger.log(eval_metrics, "eval")
            self._record_continual_eval_snapshot(
                eval_metrics,
                phase="single_stage_reset_eval",
                active_env=self._curr_task_idx,
            )

            success_key = f"episode_success_t{self._curr_task_idx}+{task}"
            reward_key = f"episode_reward_t{self._curr_task_idx}+{task}"
            baseline_rows.append(
                {
                    "task_idx": int(self._curr_task_idx),
                    "task": str(task),
                    "success": self._metric_value(eval_metrics, success_key),
                    "return": self._metric_value(eval_metrics, reward_key),
                    "seed": int(self.cfg.seed),
                    "s_steps": int(self.cfg.s_steps),
                    "eval_episodes": int(self.cfg.eval_episodes),
                    "step_1": int(self._step_1),
                    "episode": int(self._ep_idx_1),
                }
            )
            self._save_single_task_baseline_csv(baseline_rows)
            self._save_single_task_baseline_checkpoint(
                task, self._curr_task_idx, eval_metrics
            )

            self._curr_task_idx += 1

        self.logger.finish(self.agent)

    def train_single_no_global(self, pi_replay_with_glob=False):
        """
        Continual learning with a single policy network only.
        - Do not reset policy network when switching tasks.
        - Skip global policy integration stage entirely.
        """
        strict_no_replay = getattr(self, "curr_exp", "") in {"finetune_no_replay", "fine_tuning_no_replay"}
        if strict_no_replay and getattr(self.cfg, "use_glob_buffer", False):
            raise ValueError("finetune_no_replay should set `use_glob_buffer=false`.")

        # Ensure online/single policy branch is active for the whole run.
        self.agent.model.set_pi_mode("single")
        self.agent.optim_mode = "single"

        prev_eval_scope = self._eval_seen_tasks_in_single
        prev_use_dynamic_maintain = getattr(self.cfg, "use_dynamic_maintain", False)
        prev_single_pi_replay = self._single_pi_replay_with_glob

        if pi_replay_with_glob:
            if not getattr(self.cfg, "use_glob_buffer", False):
                raise ValueError(
                    "single_no_global_pi_replay requires `use_glob_buffer=true`."
                )
            # Ensure replay path is active for this experiment even if config forgot to set it.
            self.cfg.use_dynamic_maintain = True
            self._single_pi_replay_with_glob = True

        self._eval_seen_tasks_in_single = bool(
            getattr(self.cfg, "single_eval_seen_tasks", not strict_no_replay)
        )
        try:
            for task in self.tasks:
                print(
                    f"Starting task {self._curr_task_idx} ({task}), training for {self.cfg.s_steps} iterations..."
                )

                self._curr_step = 0
                self._train_single(task, self._curr_task_idx)

                # Keep replay behavior aligned with continual setting while skipping global-policy training.
                if self._curr_task_idx < len(self.tasks) - 1:
                    self._reset_buffer(self._curr_task_idx)

                self._curr_task_idx += 1

            final_eval_metrics = self.eval(mode="all")
            if strict_no_replay and self._all_eval_enabled():
                final_eval_metrics.update(self.all_eval_metrics())
                self.logger.log(final_eval_metrics, "all_eval")
            else:
                final_eval_metrics.update(self.common_metrics("single_all"))
                self.logger.log(final_eval_metrics, "eval")
            self._record_continual_eval_snapshot(
                final_eval_metrics,
                phase="final_all_eval",
                active_env=len(self.tasks) - 1,
            )

            self.logger.finish(self.agent)
        finally:
            self._eval_seen_tasks_in_single = prev_eval_scope
            self.cfg.use_dynamic_maintain = prev_use_dynamic_maintain
            self._single_pi_replay_with_glob = prev_single_pi_replay


    def _resume_single_stage_checkpoint_path(self):
        ckpt = getattr(self.cfg, "resume_single_stage_checkpoint", None)
        if ckpt in {None, "", "???"}:
            return None
        return Path(str(ckpt)).expanduser()

    def _load_buffer_checkpoint(self, fp, task_index=None):
        td, _ = process_buffer_file(
            fp,
            task_index=task_index,
            target_len=self.cfg.episode_length + 1,
        )
        return td

    def _load_single_stage_checkpoint(self):
        checkpoint_dir = self._resume_single_stage_checkpoint_path()
        if checkpoint_dir is None:
            return False
        if not checkpoint_dir.exists():
            raise FileNotFoundError(f"Resume checkpoint dir not found: {checkpoint_dir}")

        meta_path = checkpoint_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Resume checkpoint meta not found: {meta_path}")
        with meta_path.open("r") as f:
            meta = json.load(f)

        stage = str(meta.get("stage", checkpoint_dir.name.replace("single_stage_", "")))
        task_idx = int(meta["task_idx"])
        if meta.get("phase") != "after_single_before_global_merge":
            raise ValueError(
                "single_policy_global_replay resume only supports checkpoints saved "
                "after single-task training and before global-buffer merge."
            )

        agent_path = checkpoint_dir / f"agent_{stage}.pt"
        buffer_path = checkpoint_dir / f"buffer_{stage}.pt"
        glob_buffer_path = checkpoint_dir / f"glob_buffer_before_{stage}.pt"
        for fp in (agent_path, buffer_path, glob_buffer_path):
            if not fp.exists():
                raise FileNotFoundError(f"Resume checkpoint file not found: {fp}")

        print(f"Resuming from single-stage checkpoint: {checkpoint_dir}")
        if hasattr(self.agent, "load_training_state"):
            self.agent.load_training_state(
                agent_path,
                load_optimizer=bool(getattr(self.cfg, "resume_load_optimizer", True)),
            )
        else:
            self.agent.load(agent_path)

        _cfg_single = deepcopy(self.cfg)
        _cfg_single.buffer_size = self.cfg.s_buffer_size
        self.buffer = Buffer(_cfg_single)
        self.buffer.load(self._load_buffer_checkpoint(buffer_path, task_index=task_idx))

        _cfg_glob = deepcopy(self.cfg)
        _cfg_glob.buffer_size = self.cfg.glob_buffer_size
        self.buffer_glob = Buffer(_cfg_glob)
        self.buffer_glob.load(self._load_buffer_checkpoint(glob_buffer_path, task_index=None))

        self._curr_task_idx = task_idx
        self._step_1 = int(meta.get("step_1", self._step_1))
        self._step_2 = int(meta.get("step_2", self._step_2))
        self._cl_total_steps = int(meta.get("cl_total_steps", self._cl_total_steps))
        self._curr_step = int(meta.get("curr_step", self._curr_step))
        self._ep_idx_1 = int(getattr(self.buffer, "num_eps", 0))
        self._ep_idx_2 = int(getattr(self.buffer_glob, "num_eps", 0))
        self.agent.model.set_pi_mode("single")
        self.agent.optim_mode = "single"
        print(
            "Resume state loaded: "
            f"task_idx={self._curr_task_idx}, step_1={self._step_1}, "
            f"step_2={self._step_2}, cl_total_steps={self._cl_total_steps}, "
            f"single_eps={self.buffer.num_eps}, global_eps={self.buffer_glob.num_eps}."
        )
        return True

    def _finish_resumed_single_stage_task(self):
        self.agent.model.set_pi_mode("single")
        self.agent.optim_mode = "single"
        self._reset_buffer(self._curr_task_idx)

        self.agent.model.set_pi_mode("single")
        self.agent.optim_mode = "single"
        self._curr_step = 0
        self._train_global(self._curr_task_idx)
        self._curr_task_idx += 1

    def train_single_policy_global_replay(self):
        """
        Continual learning with one policy network and the same global replay phase.
        - Use the single-policy branch for online collection and replay consolidation.
        - Keep task->global replay transfer unchanged.
        - Run global replay updates on the same policy/Q nets instead of _pi_glob.
        - Keep single-stage eval on the current task; use glob_eval for seen-task eval.
        """
        if not getattr(self.cfg, "use_glob_buffer", False):
            raise ValueError(
                "single_policy_global_replay requires `use_glob_buffer=true`."
            )

        self.agent.model.set_pi_mode("single")
        self.agent.optim_mode = "single"

        resumed_single_stage = self._load_single_stage_checkpoint()
        if resumed_single_stage:
            self._finish_resumed_single_stage_task()

        while self._curr_task_idx < len(self.tasks):
            task = self.tasks[self._curr_task_idx]
            print(
                f"Starting task {self._curr_task_idx} ({task}), training for {self.cfg.s_steps} iterations..."
            )

            self.agent.model.set_pi_mode("single")
            self.agent.optim_mode = "single"

            self._curr_step = 0
            self._train_single(task, self._curr_task_idx)
            self._maybe_save_single_stage_checkpoint(task, self._curr_task_idx)

            self._reset_buffer(self._curr_task_idx)

            self.agent.model.set_pi_mode("single")
            self.agent.optim_mode = "single"
            self._curr_step = 0
            self._train_global(self._curr_task_idx)

            self._curr_task_idx += 1

        if getattr(self.cfg, "glob_eval_mpc_policy", True):
            final_eval_metrics = self.eval(mode="all")
            final_eval_metrics.update(self.common_metrics(mode="glob_all"))
            self.logger.log(final_eval_metrics, "glob_eval")
            self._record_continual_eval_snapshot(
                final_eval_metrics,
                phase="final_all_eval",
                active_env=len(self.tasks) - 1,
            )

        if getattr(self.cfg, "glob_eval_policy_only", False):
            final_eval_metrics_policy = self.eval(mode="all", force_policy=True)
            final_eval_metrics_policy.update(self.common_metrics(mode="glob_all"))
            self.logger.log(final_eval_metrics_policy, "glob_eval_policy_only")

        self.logger.finish(self.agent)

    def train(self):
        """Train a TD-MPC2 agent."""
        assert self.cfg.multitask and self.cfg.task in {
            "CW5",
            "CW10",
            "CW20",
        }
        self.curr_exp = getattr(self.cfg, "continual_learning_exp", "complete")
        print(f"Starting continual training experiment: {self.curr_exp}")
        if self.curr_exp == "complete":
            self.train_complete()
        elif self.curr_exp == "reset_per_task":
            self.train_reset_per_task()
        elif self.curr_exp in {
            "single_stage_reset_per_task",
            "original_tdmpc2_per_task",
        }:
            self.train_single_stage_reset_per_task()
        elif self.curr_exp in {
            "single_no_global",
            "single_policy_no_global",
            "no_global",
            "finetune_no_replay",
            "fine_tuning_no_replay",
        }:
            self.train_single_no_global()
        elif self.curr_exp in {
            "single_no_global_pi_replay",
            "single_policy_no_global_pi_replay",
            "no_global_pi_replay",
        }:
            self.train_single_no_global(pi_replay_with_glob=True)
        elif self.curr_exp in {
            "single_policy_global_replay",
            "one_policy_global_replay",
        }:
            self.train_single_policy_global_replay()
        else:
            raise ValueError(
                f"Unknown continual_learning_exp: {self.curr_exp}. "
                "Supported values: complete, reset_per_task, "
                "single_stage_reset_per_task, single_no_global, "
                "finetune_no_replay, single_no_global_pi_replay, "
                "single_policy_global_replay."
            )

        print("Continual training completed.")
