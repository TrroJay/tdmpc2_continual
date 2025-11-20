from time import time

import numpy as np
import torch
from tensordict.tensordict import TensorDict
from trainer.base import Trainer

from envs import make_env
from tdmpc2 import TDMPC2
import torch.multiprocessing as mp
import queue


class OnlineTrainer(Trainer):
    """Trainer class for single-task online TD-MPC2 training."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._step = 0
        self._ep_idx = 0
        self._start_time = time()

        # Optional: external SAC policy for collection
        # cfg.use_sac_for_collection: bool (default False)
        # cfg.sac_jit_path: optional path to a torch.jit scripted policy
        self._sac_policy = None
        if getattr(self.cfg, "use_sac_for_collection", False):
            jit_path = getattr(self.cfg, "sac_jit_path", None)
            if jit_path is not None:
                try:
                    # load a scripted policy which is expected to accept an observation dict or tensor
                    self._sac_policy = torch.jit.load(jit_path, map_location="cpu")
                except Exception:
                    # fallback to None; user may inject a callable later
                    self._sac_policy = None

            # Optionally support stable-baselines3 SAC models directly (no pt script required)
            sb3_path = getattr(self.cfg, "sac_model_path", None)
            sb3_backend = getattr(self.cfg, "sac_backend", None)
            if (
                self._sac_policy is None
                and sb3_backend == "sb3"
                and sb3_path is not None
            ):
                try:
                    # lazy import to avoid hard dependency unless used
                    import stable_baselines3 as sb3

                    model = sb3.SAC.load(sb3_path, device="cpu")

                    # wrapper to adapt SB3 model.predict to our expected callable signature
                    def _sb3_wrapper(obs_input):
                        # obs_input may be a dict or a tensor with batch dim
                        if isinstance(obs_input, dict):
                            # try to provide the main observation array if common key exists
                            if "obs" in obs_input:
                                np_obs = obs_input["obs"].squeeze(0).cpu().numpy()
                            else:
                                # fallback: convert all tensors to numpy and pass dict
                                np_obs = {
                                    k: v.squeeze(0).cpu().numpy()
                                    for k, v in obs_input.items()
                                }
                        else:
                            np_obs = obs_input.squeeze(0).cpu().numpy()
                        # SB3 predict returns (action, state)
                        action_np, _ = model.predict(np_obs, deterministic=True)
                        # ensure action numpy is 1D for single env; convert to tensor with batch dim
                        act_tensor = torch.from_numpy(action_np).to(
                            dtype=self.env.rand_act().dtype
                        )
                        if act_tensor.dim() == 1:
                            act_tensor = act_tensor.unsqueeze(0)
                        return act_tensor

                    # assign wrapper as callable policy
                    self._sac_policy = _sb3_wrapper
                except Exception:
                    # ignore errors: keep _sac_policy as None so user can inject manually
                    self._sac_policy = None

        # multiprocessing components
        self.num_samplers = self.cfg.num_samplers  # 假设 cfg.num_samplers 已定义
        self.data_queue = None
        self.weights_queues = []
        self.stop_event = None
        self.sampler_processes = []

    def common_metrics(self):
        """Return a dictionary of current metrics."""
        elapsed_time = time() - self._start_time
        return dict(
            step=self._step,
            episode=self._ep_idx,
            elapsed_time=elapsed_time,
            steps_per_second=self._step / elapsed_time,
        )

    def eval(self):
        """Evaluate a TD-MPC2 agent."""
        ep_rewards, ep_successes, ep_lengths = [], [], []
        for i in range(self.cfg.eval_episodes):
            obs, done, ep_reward, t = self.env.reset(), False, 0, 0
            if self.cfg.save_video:
                self.logger.video.init(self.env, enabled=(i == 0))
            while not done:
                torch.compiler.cudagraph_mark_step_begin()
                action = self.agent.act(obs, t0=t == 0, eval_mode=True)
                obs, reward, done, info = self.env.step(action)
                ep_reward += reward
                t += 1
                if self.cfg.save_video:
                    self.logger.video.record(self.env)
            ep_rewards.append(ep_reward)
            ep_successes.append(info["success"])
            ep_lengths.append(t)
            if self.cfg.save_video:
                self.logger.video.save(self._step)
        return dict(
            episode_reward=np.nanmean(ep_rewards),
            episode_success=np.nanmean(ep_successes),
            episode_length=np.nanmean(ep_lengths),
        )

    def to_td(self, obs, action=None, reward=None, terminated=None):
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
        td = TensorDict(
            obs=obs,
            action=action.unsqueeze(0),
            reward=reward.unsqueeze(0),
            terminated=terminated.unsqueeze(0),
            batch_size=(1,),
        )
        return td

    def _sac_act(self, obs):
        """Call the external SAC policy (scripted module or callable) and return an action tensor.

        This helper keeps the shape/dtype consistent with env.rand_act(). It accepts either an
        observation Tensor or a dict and returns a tensor action on CPU.
        """
        # Prepare obs for policy
        obs_input = obs
        if isinstance(obs, TensorDict) or isinstance(obs, dict):
            # convert TensorDict to plain dict of tensors for scripted module if needed
            if isinstance(obs, TensorDict):
                obs_input = {k: v.unsqueeze(0).cpu() for k, v in obs.items()}
            else:
                # assume dict of tensors
                obs_input = {
                    k: v.unsqueeze(0).cpu() if isinstance(v, torch.Tensor) else v
                    for k, v in obs.items()
                }
        else:
            # single tensor observation -> add batch dim
            obs_input = obs.unsqueeze(0).cpu()

        # If a scripted policy is loaded, call it. Otherwise, if user provided an external callable
        # on the trainer object (self._sac_policy), call that. The callable should return an action
        # with batch dimension.
        policy = self._sac_policy
        if policy is None:
            raise RuntimeError("SAC policy not available for collection")

        with torch.no_grad():
            act_out = policy(obs_input)

        # If policy returns a tuple (action, extras), try to pick first element
        if isinstance(act_out, (tuple, list)):
            action = act_out[0]
        else:
            action = act_out

        # Remove batch dim and ensure CPU tensor
        action = action.squeeze(0).cpu()
        # Ensure same dtype/shape as env.rand_act()
        ref = self.env.rand_act()
        if not isinstance(action, torch.Tensor):
            # try converting
            action = torch.tensor(action, dtype=ref.dtype)
        if action.shape != ref.shape:
            # attempt to reshape or repeat/truncate
            try:
                action = action.view_as(ref)
            except Exception:
                # fallback: create zeros and copy as much as possible
                out = torch.zeros_like(ref)
                num = min(out.numel(), action.numel())
                out.view(-1)[:num] = action.view(-1)[:num]
                action = out
        return action

    def train(self):
        """Train a TD-MPC2 agent."""
        train_metrics, done, eval_next = {}, True, False
        while self._step <= self.cfg.steps:
            # Evaluate agent periodically
            if self._step % self.cfg.eval_freq == 0:
                eval_next = True

            # Reset environment
            if done:
                if eval_next:
                    eval_metrics = self.eval()
                    eval_metrics.update(self.common_metrics())
                    self.logger.log(eval_metrics, "eval")
                    eval_next = False

                if self._step > 0:
                    if info["terminated"] and not self.cfg.episodic:
                        raise ValueError(
                            "Termination detected but you are not in episodic mode. "
                            "Set `episodic=true` to enable support for terminations."
                        )
                    train_metrics.update(
                        episode_reward=torch.tensor(
                            [td["reward"] for td in self._tds[1:]]
                        ).sum(),
                        episode_success=info["success"],
                        episode_length=len(self._tds),
                        episode_terminated=info["terminated"],
                    )
                    train_metrics.update(self.common_metrics())
                    self.logger.log(train_metrics, "train")
                    self._ep_idx = self.buffer.add(torch.cat(self._tds))

                obs = self.env.reset()
                self._tds = [self.to_td(obs)]

            # Collect experience
            if self._step > self.cfg.seed_steps:
                # If configured, prefer external SAC policy for collection
                if (
                    getattr(self.cfg, "use_sac_for_collection", False)
                    and self._sac_policy is not None
                ):
                    action = self._sac_act(obs)
                else:
                    action = self.agent.act(obs, t0=len(self._tds) == 1)
            else:
                action = self.env.rand_act()
            obs, reward, done, info = self.env.step(action)
            self._tds.append(self.to_td(obs, action, reward, info["terminated"]))

            # Update agent
            if self._step >= self.cfg.seed_steps:
                if self._step == self.cfg.seed_steps:
                    num_updates = self.cfg.seed_steps
                    print("Pretraining agent on seed data...")
                else:
                    num_updates = 1
                for _ in range(num_updates):
                    _train_metrics = self.agent.update(self.buffer)
                train_metrics.update(_train_metrics)

            if (
                self._step % self.cfg.save_checkpoint_steps == 0 or self._step == 50000
            ) and self._step > 0:
                self.logger.save_checkpoint(
                    stage=self._step, agent=self.agent, buffer=self.buffer
                )

            self._step += 1

        self.logger.finish(self.agent)


#     def train(self):
#         """
#         训练 TD-MPC2 智能体（学习器主循环）。
#         """

#         # 1. 初始化多进程组件
#         mp.set_start_method("spawn", force=True)  # 建议使用 'spawn'
#         self.data_queue = mp.Queue(maxsize=self.cfg.num_samplers * 5)
#         self.stop_event = mp.Event()
#         self.weights_queues = [mp.Queue(maxsize=1) for _ in range(self.num_samplers)]

#         # 2. 启动采样器工作进程
#         print(f"[Learner] 启动 {self.num_samplers} 个采样器工作进程...")
#         for i in range(self.num_samplers):
#             p = mp.Process(
#                 target=sampler_worker,
#                 args=(
#                     i,
#                     self.cfg,
#                     self.data_queue,
#                     self.weights_queues[i],
#                     self.stop_event,
#                     self.to_td
#                 ),
#                 daemon=True,
#             )
#             p.start()
#             self.sampler_processes.append(p)

#         # 3. 发送初始权重
#         initial_weights = self.agent.state_dict()
#         for q in self.weights_queues:
#             q.put(initial_weights)

#         # 4. 学习器主循环
#         train_metrics, done, eval_next = {}, True, False

#         while self._env_step <= self.cfg.steps:

#             # --- 评估 ---
#             if self._env_step % self.cfg.eval_freq == 0:
#                 eval_next = True

#             if eval_next:
#                 eval_metrics = self.eval()
#                 eval_metrics.update(self.common_metrics())
#                 self.logger.log(eval_metrics, "eval")
#                 eval_next = False

#             # --- (异步) 数据收集 ---
#             # 不再有 "Collect experience" 块
#             # 相反，我们从队列中获取数据

#             # (阻塞式获取：等待至少一个回合完成)
#             # 或者使用非阻塞式：
#             # while not self.data_queue.empty():
#             try:
#                 # 获取一个*完整的回合*数据
#                 episode_data, episode_stats = self.data_queue.get(timeout=1.0)

#                 # 将数据添加到缓冲区
#                 self._ep_idx = self.buffer.add(episode_data)

#                 # 更新总环境步骤
#                 steps_collected = episode_stats["episode_length"]
#                 self._env_step += steps_collected

#                 # 记录回合统计
#                 train_metrics.update(episode_stats)
#                 train_metrics.update(self.common_metrics())
#                 self.logger.log(train_metrics, "train")

#             except queue.Empty:
#                 # 如果没有数据，短暂休眠
#                 time.sleep(0.01)
#                 continue

#             # --- 更新智能体 ---
#             if self._env_step >= self.cfg.seed_steps:

#                 # 检查是否是种子阶段刚结束
#                 if (self._env_step - steps_collected) < self.cfg.seed_steps:
#                     num_updates = self.cfg.seed_steps
#                     print("[Learner] 正在对种子数据进行预训练...")
#                 else:
#                     # 匹配原始逻辑：N步 = N次更新
#                     num_updates = steps_collected

#                 for _ in range(num_updates):
#                     # 确保缓冲区足够大
#                     if len(self.buffer) > self.cfg.batch_size:
#                         _train_metrics = self.agent.update(self.buffer)
#                         train_metrics.update(_train_metrics)
#                         self._update_step += 1

#                 # --- 分发新权重 ---
#                 # 在更新后，非阻塞地将新权重放入队列
#                 if self._update_step % self.cfg.sync_freq == 0:  # 假设 cfg.sync_freq
#                     new_weights = self.agent.state_dict()
#                     for q in self.weights_queues:
#                         # 尝试放入，如果队列满则跳过（采样器将使用旧权重）
#                         try:
#                             q.put_nowait(new_weights)
#                         except queue.Full:
#                             pass

#             # --- 保存检查点 ---
#             if (
#                 self._env_step % self.cfg.save_checkpoint_steps == 0
#                 or self._env_step == 50000
#             ) and self._env_step > 0:
#                 self.logger.save_checkpoint(
#                     stage=self._env_step, agent=self.agent, buffer=self.buffer
#                 )

#             # 注意：self._step (环境步骤) 现在在数据收集块中更新

#         # 5. 清理
#         print("[Learner] 训练循环结束。正在停止工作进程...")
#         self.stop_event.set()
#         for p in self.sampler_processes:
#             p.join(timeout=5)
#             if p.is_alive():
#                 p.terminate()

#         self.logger.finish(self.agent)

# def sampler_worker( worker_id, cfg, data_queue, weights_queue, stop_event, to_td):
# 	"""
# 	一个在单独进程中运行的采样器工作进程。
# 	Args:
# 			worker_id (int): 工作进程 ID.
# 			cfg (object): 配置对象。
# 			data_queue (mp.Queue): 用于将收集到的数据（回合）发送给学习器。
# 			weights_queue (mp.Queue): 用于从学习器接收新的模型权重。
# 			stop_event (mp.Event): 用于通知此进程停止的事件。
# 	"""

# 	print(f"[Sampler {worker_id}] 启动...")

# 	# 1. 初始化环境和智能体（用于推理）
# 	# 每个工作进程必须创建自己的环境实例
# 	try:
# 		env = make_env(cfg)
# 		agent = TDMPC2(cfg)
# 		agent.eval()  # 设置为评估模式
# 	except Exception as e:
# 		print(f"[Sampler {worker_id}] 初始化失败: {e}")
# 		return

# 	# 2. 加载初始权重
# 	try:
# 		print(f"[Sampler {worker_id}] 等待初始权重...")
# 		agent.load_state_dict(weights_queue.get(timeout=60))
# 		print(f"[Sampler {worker_id}] 收到初始权重。")
# 	except Exception as e:
# 		print(f"[Sampler {worker_id}] 获取初始权重超时: {e}")
# 		return

# 	# (模拟 _sac_act, 如果需要的话)
# 	_sac_policy = None

# 	_step = 0  # 此工作进程的本地环境步骤

# 	# 3. 主采样循环
# 	while not stop_event.is_set():
# 		try:
# 			# 检查是否有新权重
# 			while not weights_queue.empty():
# 				agent.load_state_dict(weights_queue.get())

# 			# --- 替换 "Reset environment" 和 "Collect experience" ---
# 			obs = env.reset()
# 			_tds = [to_td(obs)]

# 			done = False
# 			episode_reward = 0
# 			episode_length = 0

# 			while not done:
# 				# 收集经验
# 				if _step > cfg.seed_steps:
# 					if (
# 						getattr(cfg, "use_sac_for_collection", False)
# 						and _sac_policy is not None
# 					):
# 						action = _sac_policy(obs)  # (您需要实现 _sac_act)
# 					else:
# 						action = agent.act(obs, t0=(len(_tds) == 1))
# 				else:
# 					action = env.rand_act()

# 				obs, reward, done, info = env.step(action)
# 				_tds.append(to_td(obs, action, reward, info["terminated"]))

# 				episode_reward += reward
# 				episode_length += 1
# 				_step += 1

# 			# --- 回合结束 ---
# 			episode_data = torch.cat(_tds)

# 			# 准备要发送的统计信息
# 			stats = {
# 				"episode_reward": torch.tensor(episode_reward),
# 				"episode_success": info["success"],
# 				"episode_length": episode_length,
# 				"episode_terminated": info["terminated"],
# 			}

# 			# 将数据放入队列
# 			data_queue.put((episode_data, stats))

# 		except Exception as e:
# 			print(f"[Sampler {worker_id}] 发生错误: {e}")
# 			time.sleep(1)

# 	print(f"[Sampler {worker_id}] 停止.")
