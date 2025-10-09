import os
from copy import deepcopy
from time import time
from pathlib import Path
from glob import glob

import numpy as np
import torch
from tqdm import tqdm

from common.buffer import Buffer
from trainer.base import Trainer


import os
from copy import deepcopy
from time import time
from pathlib import Path
from glob import glob

import numpy as np
import torch
from tqdm import tqdm

from common.buffer import Buffer
from trainer.base import Trainer

class OfflineContinualTrainer(Trainer):
	"""
		Trainer class for continual offline TD-MPC2 training. Here we assume tasks are learned sequentially.
		task sequence is specified in cfg.tasks, e.g. tasks=['cw5', 'cw10', 'cw20'].
	"""

	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self._start_time = time()

	def eval(self, task_idx=None):
		"""Evaluate a TD-MPC2 agent.

		If `task_idx` is None, evaluate across all tasks in cfg.tasks. If provided, evaluate only that task.
		Returns a dict of metrics keyed by task name (e.g. 'episode_reward+<task>').
		"""
		results = dict()
		if task_idx is None:
			task_range = range(len(self.cfg.tasks))
		else:
			task_range = [task_idx]
		for t_idx in tqdm(task_range, desc='Evaluating'):
			ep_rewards, ep_successes = [], []
			for _ in range(self.cfg.eval_episodes):
				obs, done, ep_reward, t = self.env.reset(t_idx), False, 0, 0
				while not done:
					torch.compiler.cudagraph_mark_step_begin()
					action = self.agent.act(obs, t0=t==0, eval_mode=True, task=t_idx)
					obs, reward, done, info = self.env.step(action)
					ep_reward += reward
					t += 1
				ep_rewards.append(ep_reward)
				ep_successes.append(info.get('success', 0))
			results.update({
				f'episode_reward+{self.cfg.tasks[t_idx]}': np.nanmean(ep_rewards),
				f'episode_success+{self.cfg.tasks[t_idx]}': np.nanmean(ep_successes),
			})
		return results

	def _load_dataset(self, task, track_size=None):
		"""Load dataset for a specific continual task.

		Priority: load saved buffer checkpoint from logs/<task>/.../checkpoints/stage_*/buffer_*.pt
		Fallback: load legacy tensordict .pt files from cfg.data_dir
		"""
		import re
		# Normalize task name: strip trailing 'v3' if present, ensure 'mw-' prefix
		task_name = task
		if task_name.endswith('v3'):
			task_name = task_name[:-3]
		if not task_name.startswith('mw-'):
			task_name = 'mw-' + task_name
		base_logs = Path.cwd() / '../../../' / 'logs'

		# helper: extract numeric stage/buffer id from path for numeric sorting
		def stage_key(p):
			s = str(p)
			m = re.search(r'stage_([0-9]+)', s)
			if m:
				return int(m.group(1))
			m2 = re.search(r'buffer_([0-9]+)\\.pt', s)
			if m2:
				return int(m2.group(1))
			return 0

		# If a specific track_size is provided, prefer buffer_<track_size>.pt files
		buffer_fps = []
		if track_size is not None:
			specific_pattern = str(base_logs / task_name / '**' / '**' / 'checkpoints' / f'stage_{track_size}' / f'buffer_{track_size}.pt')
			# print(f'Searching for buffer file matching track_size={track_size} with pattern: {specific_pattern}')
			buffer_fps = sorted(glob(specific_pattern, recursive=True))
			if not buffer_fps:
				print(f'No buffer file matching track_size={track_size} for task "{task_name}", falling back to any buffer_*.pt')
		# if no specific files found (or no track_size given), search for any buffer_*.pt
		if not buffer_fps:
			pattern = str(base_logs / task_name / '**' / 'checkpoints' / 'stage_*' / 'buffer_*.pt')
			buffer_fps = sorted(glob(pattern, recursive=True))

		if buffer_fps:
			buffer_fps = sorted(buffer_fps, key=stage_key)
			chosen = buffer_fps[-1]
			print(f'Found buffer checkpoint for task "{task_name}": {chosen}')
			_cfg = deepcopy(self.cfg)
			self.buffer = Buffer(_cfg)
			ok = self.buffer.load_buffer_checkpoint(chosen)
			if not ok:
				raise RuntimeError(f'Failed to load buffer checkpoint {chosen}')
			return

		print(f'No buffer checkpoint found for task "{task_name}" under logs/, falling back to data_dir')

		# # fallback to legacy tensordict files
		# fp = Path(os.path.join(self.cfg.data_dir, '*.pt'))
		# fps = sorted(glob(str(fp)))
		# assert len(fps) > 0, f'No data found at {fp} and no buffer checkpoint found under logs/{task_name}'
		# print(f'Found {len(fps)} files in {fp} (fallback to data_dir)')
		# if len(fps) < (20 if self.cfg.task == 'mt80' else 4):
		# 	print(f'WARNING: expected 20 files for mt80 task set, 4 files for mt30 task set, found {len(fps)} files.')

		# _cfg = deepcopy(self.cfg)
		# _cfg.episode_length = 101 if self.cfg.task == 'mt80' else 501
		# _cfg.buffer_size = 550_450_000 if self.cfg.task == 'mt80' else 345_690_000
		# _cfg.steps = _cfg.buffer_size
		# self.buffer = Buffer(_cfg)
		# for fp in tqdm(fps, desc='Loading data'):
		# 	td = torch.load(fp, weights_only=False)
		# 	assert td.shape[1] == _cfg.episode_length, \
		# 		f'Expected episode length {td.shape[1]} to match config episode length {_cfg.episode_length}, ' \
		# 		f'please double-check your config.'
		# 	self.buffer.load(td)
		# expected_episodes = _cfg.buffer_size // _cfg.episode_length
		# if self.buffer.num_eps != expected_episodes:
		# 	print(f'WARNING: buffer has {self.buffer.num_eps} episodes, expected {expected_episodes} episodes for {self.cfg.task} task set.')

	def _train(self, task):
		"""Train a TD-MPC2 agent on a specific task."""
		# Train for cfg.steps iterations, logging to logger with category 'train'
		metrics = {}
		for i in range(self.cfg.steps):

			# Update agent
			train_metrics = self.agent.update(self.buffer)

			# Evaluate agent periodically
			if i % self.cfg.eval_freq == 0 or i % 10_000 == 0:
				metrics = {
					'step': i,
					'iteration': i,
					'elapsed_time': time() - self._start_time,
				}
				metrics.update(train_metrics)
				# periodic eval across tasks (can be heavy) and pretty-print
				if i % self.cfg.eval_freq == 0:
					metrics.update(self.eval())
					self.logger.pprint_continual(metrics, self.cfg, self.current_task, self.task_num)
					if i > 0:
						self.logger.save_agent(self.agent, identifier=f'task{self.current_task}_{i}')
				# log training metrics (wandb expects 'step' key for 'train')
				self.logger.log(metrics, 'train')

		# return number of steps run for this task
		return self.cfg.steps

	def train(self):
		"""Train a TD-MPC2 agent."""
		assert self.cfg.multitask and self.cfg.task in {'cw5', 'cw10', 'cw20'}
		self.task_num = len(self.cfg.tasks)
		self.current_task = 0
		cumulative_steps = 0

		print(f"Training agent for {self.task_num} task, {self.cfg.steps} iterations per task...")
		for task in self.cfg.tasks:

			print(f"Starting task {self.current_task} ({task}), training for {self.cfg.steps} iterations...")
			# increment current task index (1-based count for display)
			self.current_task += 1
			# load dataset for this task (may set self.buffer)
			self._load_dataset(task=task, track_size=self.cfg.buffer_size)
			# train on the current task and get steps run
			steps_run = self._train(task)
			cumulative_steps += steps_run
			# after finishing current task, evaluate on all seen tasks and log to wandb
			eval_metrics = {}
			for task_idx in range(self.current_task):
				m = self.eval(task_idx)
				# merge results; m contains keys like 'episode_reward+<task>'
				eval_metrics.update(m)
			# include a step field for wandb logging
			eval_metrics['step'] = cumulative_steps
			# pretty-print multi-task evaluation and log to wandb
			self.logger.pprint_continual(eval_metrics, self.cfg)
			self.logger.log(eval_metrics, 'eval')
