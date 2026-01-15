import os
from copy import deepcopy
from time import time
from pathlib import Path
from glob import glob

import numpy as np
import torch
from tqdm import tqdm
from tensordict.tensordict import TensorDict

from common.buffer import Buffer
from trainer.base import Trainer
from envs import make_env


class OnlineContinualTrainer(Trainer):
    """Trainer class for multi-task offline TD-MPC2 training."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._step_1 = 0
        self._step_2 = 0
        self._curr_step = 0
        self._curr_task_idx = 0
        self._ep_idx = 0
        self.task_num = len(self.cfg.tasks)
        self._start_time = time()
        self.tasks = self.cfg.tasks

        self.num_samplers = self.cfg.num_samplers  # 假设 cfg.num_samplers 已定义
        self.data_queue = None
        self.weights_queues = []
        self.stop_event = None
        self.sampler_processes = []
        # todo: change agent to true agent with limited interation nums
        if self.cfg.with_agent:
            assert os.path.exists(
                self.cfg.agent_path
            ), f"Checkpoint {self.cfg.agent_path} not found! Must be a valid filepath."
            self.agent.load_adapted_net(self.cfg.agent_path)

        if self.cfg.use_value_selection:
            print("Using value-based selection to load dataset. Loading agent...")
            assert os.path.exists(
                self.cfg.old_agent_path
            ), f"Checkpoint {self.cfg.old_agent_path} not found! Must be a valid filepath."
            self.old_agent = deepcopy(self.agent)
            self.old_agent.load_adapted_net(self.cfg.old_agent_path)

    def common_metrics(self, mode="curr"):
        """Return a dictionary of current metrics."""
        elapsed_time = time() - self._start_time

        step_map = {
            "curr": self._curr_step,
            "single_all": self._step_1,
            "glob_all": self._step_2,
        }

        if mode not in step_map:
            raise ValueError(f"Unknown mode: {mode}")

        return_step = step_map[mode]

        return dict(
            step=return_step,
            episode=self._ep_idx,
            elapsed_time=elapsed_time,
            steps_per_second=return_step / elapsed_time,
        )

    def _eval(self, tasks):
        results = dict()
        for t_idx, task_name in enumerate(tasks):
            ep_rewards, ep_successes = [], []
            for _ in range(self.cfg.eval_episodes):
                obs, done, ep_reward, t = self.env.reset(t_idx), False, 0, 0
                while not done:
                    torch.compiler.cudagraph_mark_step_begin()
                    action = self.agent.act(obs, t0=t == 0, eval_mode=True, task=t_idx)
                    obs, reward, done, info = self.env.step(action)
                    ep_reward += reward
                    t += 1
                ep_rewards.append(ep_reward)
                ep_successes.append(info.get("success", 0))
            results.update(
                {
                    f"episode_reward+{task_name}": np.nanmean(ep_rewards),
                    f"episode_success+{task_name}": np.nanmean(ep_successes),
                }
            )
            # for i, (rew, suc) in enumerate(zip(ep_rewards, ep_successes)):
            #     results[f"episode_reward_all+{task_name}/ep{i}"] = rew
            #     results[f"episode_success_all+{task_name}/ep{i}"] = suc

        return results

    def eval(self, mode="single"):
        """Evaluate a TD-MPC2 agent."""
        mode_map = {
            "single": [self.tasks[self._curr_task_idx]],
            "glob": self.tasks,
        }

        if mode not in mode_map:
            raise ValueError(f"Unknown eval mode: {mode}")

        return self._eval(mode_map[mode])

    # todo: test Q\R\S and different nums and different Loss
    def select_best_episodes(
        self, td_seq: TensorDict, num_episodes: int, mode="basic"
    ) -> TensorDict:
        """Select the best episodes based on prediction error."""
        print("Selecting best episodes based on prediction error...")

        obs = td_seq["obs"]
        action = td_seq["action"]
        reward = td_seq["reward"]
        terminated = td_seq["terminated"]
        task = td_seq.get("task", None)
        print("task shape:", task.shape)

        agent_scores = self.agent.cal_episodes_value(
            obs, action, reward, terminated, task, mode=mode
        )

        old_agent_scores = self.old_agent.cal_episodes_value(
            obs, action, reward, terminated, task, mode=mode
        )

        total_scores = (
            old_agent_scores + agent_scores  # Combine scores from both agents
        )

        # total_scores = agent_scores  # Combine scores from both agents

        if num_episodes > len(total_scores):
            num_episodes = len(total_scores)

        if mode == "slice":
            # Align td_seq with scores (scores are L-1 because of next-step prediction)
            # td_seq: (N, T) -> (N, T-1)
            td_seq = td_seq[:, :-1]

            # Flatten td_seq: (N, T-1) -> (N*(T-1))
            td_seq = td_seq.reshape(-1)

            # Flatten scores: (N, T-1) -> (N*(T-1))
            total_scores = total_scores.reshape(-1)

            print(
                f"Reshaped for selection: td_seq={td_seq.shape}, scores={total_scores.shape}"
            )

        # Select largest errors
        topk = torch.topk(total_scores, k=num_episodes)
        indices = topk.indices

        # print(f"Selected episode indices: {indices.tolist()}")
        return td_seq[indices], indices

    def _load_single_dataset(
        self, task_name, task_index, track_size=None, mode="single"
    ) -> (TensorDict, dict):
        import re

        # todo: optimize the path search logic
        base_logs = (
            Path.cwd() / "../../../" / "logs"
        )  # find the logs/ directory which saves checkpoints

        # helper: extract numeric stage/buffer id from path for numeric sorting
        def stage_key(p):
            s = str(p)  # convert to string
            # Prioritize processed files: (id, 1) > (id, 0)
            priority = 1 if "processed" in s else 0
            m = re.search(r"stage_([0-9]+)", s)
            if m:
                return int(m.group(1)), priority
            m2 = re.search(r"buffer_([0-9]+).*\.pt", s)
            if m2:
                return int(m2.group(1)), priority
            return 0, priority

        # If a specific track_size is provided, prefer buffer_<track_size>.pt files
        buffer_fps = []  # buffer_file_paths(List[str])
        if track_size is not None:
            specific_pattern = str(
                base_logs
                / task_name
                / "**"
                / "**"
                / "checkpoints"
                / f"stage_{track_size}"
                / f"buffer_{track_size}*.pt"
            )
            buffer_fps = sorted(
                glob(specific_pattern, recursive=True)
            )  # glob for searching for matching files
            if not buffer_fps:
                print(
                    f'No buffer file matching track_size={track_size} for task "{task_name}", falling back to any buffer_*.pt'
                )
        # if no specific files found (or no track_size given), search for any buffer_*.pt
        if not buffer_fps:
            print(f'Searching for any available buffer file for task "{task_name}"...')
            pattern = str(
                base_logs / task_name / "**" / "checkpoints" / "stage_*" / "buffer_*.pt"
            )
            buffer_fps = sorted(glob(pattern, recursive=True))

        target_len = 101
        if buffer_fps:  # found some buffer
            buffer_fps = sorted(buffer_fps, key=stage_key)
            chosen = buffer_fps[-1]

            chosen_path = Path(chosen)
            needs_save = False

            if "processed" in chosen_path.name:
                print(
                    f'Found processed buffer checkpoint for task "{task_name}": {chosen}'
                )
            else:
                # Fallback check: if we picked a raw file, check if a processed sibling exists
                processed_path = chosen_path.with_name(
                    f"{chosen_path.stem}_processed.pt"
                )
                if processed_path.exists():
                    print(
                        f"Found processed buffer checkpoint (via fallback check): {processed_path}"
                    )
                    chosen = str(processed_path)
                else:
                    print(
                        f'Found raw buffer checkpoint for task "{task_name}": {chosen}'
                    )
                    needs_save = True

            td_seq, metadata = process_pt_file(
                chosen, task_index=task_index, target_len=target_len
            )

            if needs_save:
                processed_path = chosen_path.with_name(
                    f"{chosen_path.stem}_processed.pt"
                )
                if not processed_path.exists():
                    print(f"Saving processed buffer to {processed_path}...")
                    # Construct checkpoint dict matching Buffer.save_buffer format
                    checkpoint = {
                        "buffer_data": td_seq,
                        "num_eps": metadata.get("num_eps", td_seq.shape[0]),
                        "capacity": metadata.get("capacity", td_seq.shape[0]),
                        "step": metadata.get("step", 0),
                        "cfg": metadata.get(
                            "cfg",
                            (
                                self.cfg.__dict__
                                if hasattr(self.cfg, "__dict__")
                                else dict(self.cfg)
                            ),
                        ),
                        "storage_device": "cpu",
                    }
                    torch.save(checkpoint, processed_path)
                else:
                    print(
                        f"Processed file {processed_path} already exists, skipping save."
                    )

            if mode == "glob" and self.cfg.use_glob_buffer:
                # todo: change the episodes number
                td_seq["task"] = torch.full_like(td_seq["task"], task_index)
                print(f"task {task_name} set to {task_index} for glob buffer.")
                print(f"Using only first {2000} episodes for glob buffer.")
                list_td_seq = []
                selected_num = 1000
                original_td_seq = td_seq[:selected_num]
                td_seq = td_seq[:1000]
                td_seq, indices = self.select_best_episodes(td_seq, num_episodes=250)
                # import matplotlib.pyplot as plt

                # nums = [100, 150, 200, 250, 500, 750]
                # nums = [100 * n for n in nums]
                # fig, axes = plt.subplots(2, 3, figsize=(18, 10))
                # axes = axes.flatten()

                # for index, num in enumerate(nums):
                #     _td_seq = original_td_seq.clone()
                #     # td_seq = td_seq[:250]
                #     # td_seq = self.select_best_episodes(
                #     #     td_seq, num_episodes=self.cfg.selected_episodes_nums[task_index]
                #     # )
                #     td_seq, indices = self.select_best_episodes(
                #         _td_seq, num_episodes=num, mode="slice"
                #     )
                #     current_indices = indices.tolist()
                #     list_td_seq.append(current_indices)

                #     # Calculate counts and ratios for thresholds
                #     thresholds = [50, 100, 250, 500]
                #     print(f"Stats for num_episodes={num}:")
                #     for thresh in thresholds:
                #         count = sum(1 for x in current_indices if x < thresh)
                #         ratio = (
                #             count / len(current_indices)
                #             if len(current_indices) > 0
                #             else 0
                #         )
                #         print(f"  < {thresh}: count={count}, ratio={ratio:.4f}")

                #     print(f"Indices list: {current_indices}")

                #     # Plotting
                #     ax = axes[index]
                #     ax.hist(
                #         current_indices,
                #         bins=range(0, 100 * (selected_num + 1), 100),
                #         alpha=0.7,
                #         color="blue",
                #         edgecolor="black",
                #     )
                #     ax.set_title(f"Num Episodes: {num}")
                #     ax.set_xlabel("Episode Index")
                #     ax.set_ylabel("Frequency")
                #     ax.set_xlim(0, 100 * (selected_num + 1))

                # plt.tight_layout()
                # plot_filename = f"indices_distribution_{task_name}.png"
                # plt.savefig(plot_filename)
                # plt.close()
                # print(f"Saved distribution plot to {plot_filename}")

                # # Calculate intersection of indices across all num_episodes settings
                # if list_td_seq:
                #     common_indices = set(list_td_seq[0])
                #     for indices in list_td_seq[1:]:
                #         common_indices.intersection_update(indices)
                #     print(
                #         f"Common indices across all settings: {sorted(list(common_indices))}"
                #     )
                #     print(f"Number of common indices: {len(common_indices)}")

        return td_seq, metadata

    def _load_dataset(self, mode="single"):  # mode: single or glob
        """Load dataset for offline training."""

        if mode == "single":
            load_tasks_names = self.cfg.tasks
            track_size = [self.cfg.buffer_size]
            if self.cfg.task == "mt2-hammer-faucet":
                buffer_scale = 2
            elif self.cfg.task == "mt5":
                buffer_scale = 5
            else:
                buffer_scale = 1
        elif mode == "glob":
            load_tasks_names = self.cfg.glob_buffer_tasks
            track_size = self.cfg.glob_buffer_len
            buffer_scale = 1

        for task_index, task in enumerate(load_tasks_names):

            print(f"Starting loading task {task_index} ({task})")

            # Normalize task name: strip trailing 'v3' if present, ensure 'mw-' prefix
            task_name = task
            if task_name.endswith("v3"):
                task_name = task_name[:-3]
            if not task_name.startswith("mw-"):
                task_name = "mw-" + task_name

            # todo: edit _load_single_dataset
            td_seq, metadata = self._load_single_dataset(
                task_name,
                task_index,
                track_size=(track_size[task_index] if track_size[task_index] else None),
                mode=mode,
            )

            torch.cuda.empty_cache()
            E, L = td_seq.shape[:2]

            if mode == "single":
                if task_index == 0:
                    # _cfg.steps = max(_cfg.steps, _cfg.buffer_size)
                    _cfg = deepcopy(self.cfg)
                    _cfg.episode_length = L
                    _cfg.buffer_size = max(
                        _cfg.buffer_size * buffer_scale, int(buffer_scale * E * L)
                    )
                    print("Initializing buffer with capacity:", _cfg.buffer_size)
                    self.buffer = Buffer(_cfg)
                else:
                    if getattr(self.buffer.cfg, "episode_length", None) != L:
                        self.buffer.cfg.episode_length = L
                self.buffer.load(td_seq)

            elif mode == "glob":
                if task_index == 0:
                    _cfg = deepcopy(self.cfg)
                    _cfg.episode_length = L
                    _cfg.buffer_size = self.cfg.glob_buffer_size
                    print("Initializing buffer with capacity:", _cfg.buffer_size)
                    self.buffer_glob = Buffer(_cfg)
                else:
                    if getattr(self.buffer_glob.cfg, "episode_length", None) != L:
                        self.buffer_glob.cfg.episode_length = L
                self.buffer_glob.load(td_seq)

            print(f"Loaded sequences: episodes={E}, length={L}")

    # assert False, "Stop here for debug."

    def _init_buffer(self, mode="single"):
        # init current task buffer
        print(f"Initializing buffer with capacity: {self.cfg.buffer_size}")
        _cfg_single = deepcopy(self.cfg)
        _cfg_single.buffer_size = self.cfg.s_buffer_size
        self.buffer = Buffer(_cfg_single)

        # init glob buffer
        if getattr(self.cfg, "use_glob_buffer", False) and self.cfg.use_glob_buffer:
            _cfg_glob = deepcopy(self.cfg)
            if hasattr(self.cfg, "glob_buffer_size"):
                _cfg_glob.buffer_size = self.cfg.glob_buffer_size
            else:
                assert False, "glob_buffer_size not found in cfg!"
            print(f"Initializing glob buffer with capacity: {_cfg_glob.buffer_size}")
            self.buffer_glob = Buffer(_cfg_glob)

        # init synthetic buffer
        if getattr(self.cfg, "use_synthetic_buffer", False):
            print(
                f"Initializing synthetic buffer with capacity: {self.cfg.synthetic_buffer_size}"
            )
            _cfg_synthetic = deepcopy(self.cfg)
            _cfg_synthetic.buffer_size = self.cfg.synthetic_buffer_size
            self.buffer_synthetic = Buffer(_cfg_synthetic)

    def _reset_buffer(self, mode="single", task_idx=None, use_select_best=False):
        # move old task data to glob buffer
        if (
            self.cfg.use_glob_buffer
            and hasattr(self, "buffer")
            and self.buffer.num_eps > 0
        ):
            print(f"Moving data from task {task_idx} to glob buffer...")
            try:
                # Retrieve data from current buffer
                # Accessing private members to get storage
                total_steps = self.buffer.num_eps * self.cfg.episode_length
                transitions = self.buffer._buffer._storage._storage[:total_steps]

                # Convert to sequences
                t_idx = task_idx if task_idx is not None else 0
                td_seq = _convert_transitions_to_sequences(
                    transitions, self.cfg.episode_length, t_idx
                )
                # we will remove "episodes" key in transitions and func "load" will add it back
                # return
                # td_seq = TensorDict(
                #     {
                #         "obs": obs_out,
                #         "action": act_out,
                #         "reward": rew_out,
                #         "terminated": ter_out,
                #         "task": task_out,
                #     },
                #     batch_size=(E, L),
                # )

                if getattr(self.cfg, "use_epi_select", False):
                    # Use a default number if not specified in config
                    num_select = getattr(self.cfg, "selected_epi_num", 1_000)
                    print(f"Selecting best {num_select} episodes...")
                    td_seq, _ = self.select_best_episodes(
                        td_seq, num_episodes=num_select
                    )

                self.buffer_glob.load(td_seq)
                print(f"Moved {td_seq.shape[0]} episodes to glob buffer.")
            except Exception as e:
                print(f"Error moving data to glob buffer: {e}")

        # reset current task buffer
        print("Resetting current task buffer...")

        if hasattr(self, "buffer"):
            del self.buffer
            import gc

            gc.collect()
            torch.cuda.empty_cache()

        _cfg_single = deepcopy(self.cfg)
        _cfg_single.buffer_size = self.cfg.s_buffer_size
        self.buffer = Buffer(_cfg_single)

    def to_td(self, obs, action=None, reward=None, terminated=None, task=None):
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

        # 新增：处理 task 字段
        if task is None:
            task = torch.tensor(0, dtype=torch.long)
        elif not isinstance(task, torch.Tensor):
            task = torch.tensor(task, dtype=torch.long)
        task = task.cpu()

        td = TensorDict(
            obs=obs,
            action=action.unsqueeze(0),
            reward=reward.unsqueeze(0),
            terminated=terminated.unsqueeze(0),
            task=task.unsqueeze(0),  # 将 task 加入 TensorDict
            batch_size=(1,),
        )
        return td

    def _train_single(self, task, task_idx):
        """Train a TD-MPC2 agent."""

        self.agent.model.set_pi_mode("single")

        (
            train_metrics_single,
            train_metrics_all,
            dynamic_maintain_metrics,
            done,
            eval_next,
        ) = ({}, {}, {}, True, False)
        while self._curr_step <= self.cfg.s_steps:  # the interation steps

            # Evaluate agent periodically
            if self._curr_step % self.cfg.s_eval_freq == 0:
                eval_next = True

            # Reset environment
            if done:
                if eval_next:

                    if self.cfg.continual_learning:
                        eval_metrics = self.eval(mode="all")
                    else:
                        eval_metrics = self.eval(mode="single")
                    eval_metrics.update(self.common_metrics())

                    self.logger.log(eval_metrics, "eval")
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
                            f"episode_success+{task}": info["success"],
                        }
                    )

                    train_metrics_single.update(self.common_metrics(mode="curr"))
                    self.logger.log(train_metrics_single, "train")

                    train_metrics_all.update(
                        {
                            f"episode_reward": torch.tensor(
                                [td["reward"] for td in self._tds[1:]]
                            ).sum(),
                            f"episode_success": info["success"],
                            f"episode_length": len(self._tds),
                            f"episode_terminated": info["terminated"],
                        }
                    )

                    train_metrics_all.update(self.common_metrics(mode="all"))
                    self.logger.log(train_metrics_all, "train")

                    if self.cfg.use_dynamic_maintain:
                        dynamic_maintain_metrics.update(self.common_metrics())
                        self.logger.log(dynamic_maintain_metrics, "dynamic_maintain")

                    # add tds to replay buffer
                    self._ep_idx = self.buffer.add(torch.cat(self._tds))

                obs = self.env.reset(task_idx)
                self._tds = [self.to_td(obs, task=task_idx)]

            # Collect experience
            if self._curr_step > self.cfg.seed_steps:
                # If configured, prefer external SAC policy for collection
                action = self.agent.act(
                    obs, t0=len(self._tds) == 1, task=current_task_idx
                )
            else:
                # random collection during seeding
                action = self.env.rand_act()
            obs, reward, done, info = self.env.step(action)
            # create and store step to TensorDict by episode
            self._tds.append(
                self.to_td(
                    obs, action, reward, info["terminated"], task=current_task_idx
                )
            )

            # Update agent
            if self._curr_step >= self.cfg.seed_steps:
                if self._curr_step == self.cfg.seed_steps:
                    num_updates = self.cfg.seed_steps
                    print("Pretraining agent on seed data...")
                else:
                    num_updates = 1
                for _ in range(num_updates):
                    _train_metrics = self.agent.update(self.buffer, mode="basic")
                    if self.cfg.use_dynamic_maintain:
                        _dynamic_maintain_metrics = self.agent.update(
                            self.buffer_glob, mode="dynamic_maintain"
                        )
                # todo:
                train_metrics.update(_train_metrics)
                if self.cfg.use_dynamic_maintain:
                    dynamic_maintain_metrics.update(_dynamic_maintain_metrics)

            if (
                self._curr_step % self.cfg.save_checkpoint_steps == 0
                and self._curr_step < self.cfg.steps / 2
            ) and self._curr_step > 0:

                self.logger.save_checkpoint(
                    stage=self._step_1, agent=self.agent, buffer=self.buffer
                )
            self._step_1 += 1
            self._curr_step += 1
        self.logger.finish(self.agent)

    def _train_global(self):

        self.agent.model.set_pi_mode("glob")

        train_metrics, done, eval_next = {}, True, False
        epi_task_idx = 0

        while self._curr_step <= self.cfg.steps:  # the interation steps

            # Evaluate agent periodically
            if self._curr_step % self.cfg.eval_freq == 0:
                eval_next = True

            # Reset environment
            if done:
                if eval_next:

                    eval_metrics = self.eval(mode="glob")
                    eval_metrics.update(self.common_metrics(mode="glob_all"))

                    self.logger.log(eval_metrics, "glob_eval")
                    eval_next = False

                if self._curr_step > 0:
                    if info["terminated"] and not self.cfg.episodic:
                        raise ValueError(
                            "Termination detected but you are not in episodic mode. "
                            "Set `episodic=true` to enable support for terminations."
                        )
                    train_metrics.update(
                        {
                            f"episode_reward+{self.tasks[epi_task_idx]}": torch.tensor(
                                [td["reward"] for td in self._tds[1:]]
                            ).sum()
                        },
                        # episode_success=info["success"],
                        episode_length=len(self._tds),
                        episode_terminated=info["terminated"],
                    )
                    train_metrics.update(self.common_metrics(mode="glob_all"))
                    self.logger.log(train_metrics, "glob_train")
                    # if self.cfg.use_dynamic_maintain:
                    #     dynamic_maintain_metrics.update(self.common_metrics())
                    #     self.logger.log(dynamic_maintain_metrics, "dynamic_maintain")

                    # add tds to replay buffer
                    # print("shape of concatenated tds:", torch.cat(self._tds).shape)
                    self._ep_idx = self.buffer_synthetic.add(torch.cat(self._tds))

                obs = self.env.reset(epi_task_idx)
                z = self.agent.init_state(obs, task=epi_task_idx)
                self._tds = [self.to_td(z, task=epi_task_idx)]

                # todo: upgrade done logic
                # update tasks periodically
                epi_task_idx += 1
                if epi_task_idx == len(self.cfg.tasks):
                    epi_task_idx = 0

            action = self.agent.act(
                z, t0=len(self._tds) == 1, task=epi_task_idx, mode="virtual"
            )
            action = action.squeeze(0)
            z, reward, done, info = self.agent.step(z, action, task=epi_task_idx)

            # create and store step to TensorDict by episode
            # print("shape ",self.to_td(z, action, reward, info["terminated"], task=epi_task_idx))
            self._tds.append(
                self.to_td(z, action, reward, info["terminated"], task=epi_task_idx)
            )

            # Pretrain agent with global buffer
            if self._curr_step == 0:
                print("Pretraining agent on global buffer data...")
                for _ in range(self.cfg.seed_steps):
                    _train_metrics = self.agent.virtual_update(self.buffer_glob)
                train_metrics.update(_train_metrics)
                eval_next = True

            # todo: change to normal
            if self._curr_step >= self.cfg.seed_steps:
                if self._curr_step == self.cfg.seed_steps:
                    num_updates = self.cfg.seed_steps
                    print("Pretraining agent on seed data...")
                else:
                    num_updates = 1
                for _ in range(num_updates):
                    _train_metrics = self.agent.virtual_update(
                        self.buffer_glob, self.buffer_synthetic
                    )
                    # if self.cfg.use_dynamic_maintain:
                    #     _dynamic_maintain_metrics = self.agent.update(
                    #         self.buffer_global, mode="dynamic_maintain"
                    #     )
                # print("Virtual pretrain done.")
                train_metrics.update(_train_metrics)
            # todo:
            # if self.cfg.use_dynamic_maintain:
            #     dynamic_maintain_metrics.update(_dynamic_maintain_metrics)

            if (
                self._curr_step % self.cfg.save_checkpoint_steps == 0
                and self._curr_step > 0
            ):
                self.logger.save_checkpoint(
                    stage=self._step_2, agent=self.agent, buffer=self.buffer
                )
            self._curr_step += 1
        self.logger.finish(self.agent)

    def train(self):
        """Train a TD-MPC2 agent."""
        assert self.cfg.multitask and self.cfg.task in {
            "CW5",
            "CW10",
            "CW20",
            "offline-cw-hammer",
            "offline-cw-faucet",
            "offline-cw-push",
        }
        # tasks here have been set to names of continual tasks

        print(
            f"Training agent for {self.task_num} task, {self.cfg.steps} iterations per task..."
        )
        for task in self.cfg.tasks:

            print(
                f"Starting task {self._curr_task} ({task}), training for {self.cfg.s_steps} iterations..."
            )

            self._curr_step = 0
            self._train_single(task, self._curr_task)

            self._curr_step = 0
            self._train_global(task, self._curr_task)

            # 任务结束后的最终评估
            # final_eval_metrics = {}
            # print(f"Evaluating on all {self.current_task} seen tasks...")
            # for task_idx in range(self.current_task):
            #     m = self.eval(task_idx)
            #     final_eval_metrics.update(m)

            # 为最终评估结果添加全局步数
            # final_eval_metrics["step"] = cumulative_steps
            # final_eval_metrics["elapsed_time"] = time() - self._start_time

            # self.logger.pprint_continual(final_eval_metrics, self.cfg)
            self._curr_task += 1

            # 使用 'eval' category 来 log 最终评估结果
            # 注意：这里不再需要构造 wandb_final_eval，直接使用 final_eval_metrics 即可
            self.logger.log(final_eval_metrics, "eval")


def _is_seq_tensordict(x) -> bool:
    # 期望 obs/action 等是 [E, L, ...]
    try:
        return isinstance(x, TensorDict) and "obs" in x.keys() and x["obs"].ndim == 3
    except Exception:
        return False


def _is_transitions_tensor_dict(x) -> bool:
    # 期望 obs/action 等是 [N, ...] 且有 episode 字段
    try:
        return (
            isinstance(x, TensorDict)
            and all(
                k in x.keys()
                for k in ("obs", "action", "reward", "terminated", "episode")
            )
            and x["obs"].ndim == 2
        )
    except Exception:
        return False


def _convert_transitions_to_sequences(
    td: TensorDict, target_len: int, task_index: int
) -> TensorDict:
    """将 transition-major 的 TensorDict（含 episode 字段）按轨迹对齐为 [E, L, ...]
    returns:
        TensorDict(
        {
            "obs": obs_out,
            "action": act_out,
            "reward": rew_out,
            "terminated": ter_out,
            "task": task_out,
        },
        batch_size=(E, L),
    )
    """
    obs = td["obs"]  # (N, obs_dim)
    act = td["action"]  # (N, act_dim)
    rew = td["reward"]  # (N,)
    ter = td["terminated"]  # (N,)
    epi = td["episode"].to(torch.long)  # (N,)

    order = torch.argsort(epi, stable=True)  # return the indexes that would sort epi
    epi_sorted = epi[order]
    splits = torch.where(epi_sorted[1:] != epi_sorted[:-1])[0] + 1
    groups = torch.tensor_split(order, splits.tolist())

    kept = []
    for g in groups:
        # 筛选严格等于 target_len 的轨迹，且首行动作为 NaN（作为初始观测行）
        # almost all traj.s in our dataset satisfy this
        if g.numel() != target_len:
            continue
        first_a = act[g[0]]
        if not torch.isnan(first_a).any():
            continue
        kept.append(g)

    if len(kept) == 0:
        raise RuntimeError(
            f"length of kept is 0. Cannot find any trajectory with length={target_len} and first action as NaN."
        )

    E = len(kept)  # number of episodes
    L = target_len  # length of each episode
    obs_dim = obs.shape[1]
    act_dim = act.shape[1]
    dev = obs.device

    obs_out = torch.empty(E, L, obs_dim, dtype=obs.dtype)
    act_out = torch.empty(E, L, act_dim, dtype=act.dtype)
    rew_out = torch.empty(E, L, dtype=rew.dtype)
    ter_out = torch.empty(E, L, dtype=ter.dtype)
    task_out = torch.full((E, L), int(task_index), dtype=torch.long, device=dev)

    for e, g in enumerate(kept):
        obs_out[e] = obs[g]
        act_out[e] = act[g]
        rew_out[e] = rew[g]
        ter_out[e] = ter[g]

    seq_td = TensorDict(
        {
            "obs": obs_out,
            "action": act_out,
            "reward": rew_out,
            "terminated": ter_out,
            "task": task_out,
        },
        batch_size=(E, L),
    )
    return seq_td


def process_pt_file(path: str, task_index: int, target_len: int) -> (TensorDict, dict):
    """
    读取 .pt 文件并规范化为按轨迹对齐的 TensorDict，batch_size=(E, target_len)。
    支持三种输入：
    1) 直接就是序列化 TensorDict（[E, L, ...]）-> 直接返回并补充 task 字段
    2) dict 包装，且 buffer_data 已是序列化 TensorDict -> 取出返回并补充 task 字段
    3) dict 包装，buffer_data 为 transition-major TensorDict（含 episode）-> 转换后返回并补充 task 字段
    """
    obj = torch.load(path, map_location="cpu", weights_only=False)
    metadata = {}

    if _is_seq_tensordict(obj):
        print("is seq tensordict")
        td = obj
        metadata["num_eps"] = td.shape[0]
        metadata["capacity"] = td.shape[0]
    elif isinstance(obj, dict) and "buffer_data" in obj:
        for k in ["num_eps", "capacity", "step", "cfg"]:
            if k in obj:
                metadata[k] = obj[k]

        # our usual case
        inner = obj["buffer_data"]
        if _is_seq_tensordict(inner):
            print("is seq tensordict in dict")
            td = inner
        elif _is_transitions_tensor_dict(inner):
            print("is transitions tensordict in dict")
            td = _convert_transitions_to_sequences(inner, target_len, task_index)
            metadata["num_eps"] = td.shape[0]
        else:
            raise TypeError(f"不支持的 buffer_data 结构：{type(inner)}")
    else:
        raise TypeError(
            f"不支持的 .pt 顶层类型：{type(obj)}（需要 TensorDict 或包含 buffer_data 的 dict）"
        )

    # basic checks
    if not isinstance(td, TensorDict):
        raise TypeError("处理后数据不是 TensorDict")
    if "obs" not in td.keys() or td["obs"].ndim != 3:
        raise ValueError("处理后数据缺少 obs 或维度不是 [E, L, obs_dim]")
    if td.shape[1] != target_len:
        raise AssertionError(
            f"序列时间维为 {td.shape[1]}，与期望的 target_len={target_len} 不一致"
        )

    # add task field if missing
    if "task" not in td.keys() or td["task"].shape != td.shape[:2]:
        E, L = td.shape[:2]
        dev = td["obs"].device
        td.set(
            "task", torch.full((E, L), int(task_index), dtype=torch.long, device=dev)
        )

    return td, metadata
