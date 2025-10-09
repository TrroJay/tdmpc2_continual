import torch
from tensordict.tensordict import TensorDict
from torchrl.data.replay_buffers import ReplayBuffer, LazyTensorStorage
from torchrl.data.replay_buffers.samplers import SliceSampler


class Buffer():
	"""
	Replay buffer for TD-MPC2 training. Based on torchrl.
	Uses CUDA memory if available, and CPU memory otherwise.
	"""

	def __init__(self, cfg):
		self.cfg = cfg
		self._device = torch.device('cuda:0')
		self._capacity = min(cfg.buffer_size, cfg.steps)
		self._sampler = SliceSampler(
			num_slices=self.cfg.batch_size,
			end_key=None,
			traj_key='episode',
			truncated_key=None,
			strict_length=True,
			cache_values=cfg.multitask,
		)
		self._batch_size = cfg.batch_size * (cfg.horizon+1)
		self._num_eps = 0

	@property
	def capacity(self):
		"""Return the capacity of the buffer."""
		return self._capacity

	@property
	def num_eps(self):
		"""Return the number of episodes in the buffer."""
		return self._num_eps

	def _reserve_buffer(self, storage):
		"""
		Reserve a buffer with the given storage.
		"""
		return ReplayBuffer(
			storage=storage,
			sampler=self._sampler,
			pin_memory=False,
			prefetch=0,
			batch_size=self._batch_size,
		)

	def _init(self, tds):
		"""Initialize the replay buffer. Use the first episode to estimate storage requirements."""
		print(f'Buffer capacity: {self._capacity:,}')
		mem_free, _ = torch.cuda.mem_get_info()
		bytes_per_step = sum([
				(v.numel()*v.element_size() if not isinstance(v, TensorDict) \
				else sum([x.numel()*x.element_size() for x in v.values()])) \
			for v in tds.values()
		]) / len(tds)
		total_bytes = bytes_per_step*self._capacity
		print(f'Storage required: {total_bytes/1e9:.2f} GB')
		# Heuristic: decide whether to use CUDA or CPU memory
		storage_device = 'cuda:0' if 2.5*total_bytes < mem_free else 'cpu'
		print(f'Using {storage_device.upper()} memory for storage.')
		self._storage_device = torch.device(storage_device)
		return self._reserve_buffer(
			LazyTensorStorage(self._capacity, device=self._storage_device)
		)

	def load(self, td):
		"""
		Load a batch of episodes into the buffer. This is useful for loading data from disk,
		and is more efficient than adding episodes one by one.
		"""
		num_new_eps = len(td)
		episode_idx = torch.arange(self._num_eps, self._num_eps+num_new_eps, dtype=torch.int64)
		td['episode'] = episode_idx.unsqueeze(-1).expand(-1, td['reward'].shape[1])
		if self._num_eps == 0:
			self._buffer = self._init(td[0])
		td = td.reshape(td.shape[0]*td.shape[1])
		self._buffer.extend(td)
		self._num_eps += num_new_eps
		return self._num_eps

	def add(self, td):
		"""Add an episode to the buffer."""
		td['episode'] = torch.full_like(td['reward'], self._num_eps, dtype=torch.int64)
		if self._num_eps == 0:
			self._buffer = self._init(td)
		self._buffer.extend(td)
		self._num_eps += 1
		return self._num_eps

	def _prepare_batch(self, td):
		"""
		Prepare a sampled batch for training (post-processing).
		Expects `td` to be a TensorDict with batch size TxB.
		"""
		td = td.select("obs", "action", "reward", "terminated", "task", strict=False).to(self._device, non_blocking=True)
		obs = td.get('obs').contiguous()
		action = td.get('action')[1:].contiguous()
		reward = td.get('reward')[1:].unsqueeze(-1).contiguous()
		terminated = td.get('terminated', None)
		if terminated is not None:
			terminated = td.get('terminated')[1:].unsqueeze(-1).contiguous()
		else:
			terminated = torch.zeros_like(reward)
		task = td.get('task', None)
		if task is not None:
			task = task[0].contiguous()
		return obs, action, reward, terminated, task

	def sample(self):
		"""Sample a batch of subsequences from the buffer."""
		td = self._buffer.sample().view(-1, self.cfg.horizon+1).permute(1, 0)
		return self._prepare_batch(td)
	
	# note: save the buffer to disk for continual learning
	def save_buffer(self, filepath, step):
		"""Save the current buffer state to disk for continual learning."""
		if hasattr(self, '_buffer'):
			# Create checkpoint dictionary with buffer data and metadata
			cfg_dict = self.cfg.__dict__ if hasattr(self.cfg, '__dict__') else dict(self.cfg)
			checkpoint = {
				'buffer_data': self._buffer._storage._storage,  # The actual data storage
				'num_eps': self._num_eps,
				'capacity': self._capacity,
				'step': step,
				'cfg': cfg_dict,
				'storage_device': str(self._storage_device),
			}
			# Save to specified filepath
			torch.save(checkpoint, filepath)
			# print(f'Saved buffer checkpoint with {self._num_eps} episodes to {filepath}')
		else:
			print(f'Warning: No buffer data to save at step {step}')
			
	def load_buffer_checkpoint(self, filepath):
		"""Load buffer state from a checkpoint file for continual learning."""
		try:
			checkpoint = torch.load(filepath)
			print(f'Loading buffer checkpoint from {filepath}')

			self.load(checkpoint)
			
			# Validate checkpoint structure
			required_keys = ['buffer_data', 'num_eps', 'capacity', 'step', 'cfg']
			for key in required_keys:
				if key not in checkpoint:
					raise ValueError(f'Missing key "{key}" in checkpoint file')
			
			# Restore buffer state
			self._num_eps = checkpoint['num_eps']
			self._capacity = checkpoint['capacity']

			# Initialize buffer if not already done
			if not hasattr(self, '_buffer'):
				# Create a dummy tensordict for initialization
				dummy_td = None
				# we'll initialize after we reconstruct a batched TensorDict below
			
			# Attempt to reconstruct a batched TensorDict (num_eps x episode_length x ...) and
			# load it through the public Buffer.load() method so the storage is initialized
			# properly via extend(). This avoids relying on torchrl internals.
			data = checkpoint['buffer_data']
			num_eps = self._num_eps
			loaded = False
			try:
				# If data is already a batched TensorDict-like (num_eps, ep_len, ...)
				if hasattr(data, 'get') or isinstance(data, TensorDict):
					# assume it's already in the right batched form
					print(f'Buffer data is already a batched TensorDict with shape {data.shape}')
					td_batch = data
				elif isinstance(data, (list, tuple)) and len(data) > 0:
					# Determine if elements are per-episode or per-step
					n = len(data)
					# Try to get episode length from saved cfg or infer
					ep_len = None
					if isinstance(checkpoint.get('cfg', {}), dict):
						ep_len = checkpoint['cfg'].get('episode_length', None)
					if ep_len is None and num_eps > 0 and n % num_eps == 0:
						ep_len = n // num_eps
					# If n == num_eps, assume each element is an episode
					if n == num_eps:
						# stack per-episode tensors into a batch
						keys = list(data[0].keys()) if hasattr(data[0], 'keys') else []
						batched = {}
						for k in keys:
							batched[k] = torch.stack([ep[k] for ep in data], dim=0)
						td_batch = TensorDict(batched, batch_size=(num_eps, batched[keys[0]].shape[1]) if keys else (num_eps,))
					elif ep_len is not None and num_eps > 0:
						# data is sequence of steps; group into episodes
						episodes = []
						for i in range(num_eps):
							chunk = data[i*ep_len:(i+1)*ep_len]
							# chunk is a list of step-dicts/TensorDicts
							keys = list(chunk[0].keys())
							ep_dict = {k: torch.stack([step[k] for step in chunk], dim=0) for k in keys}
							episodes.append(ep_dict)
						# now stack episodes into a batched dict
						batched = {}
						for k in keys:
							batched[k] = torch.stack([ep[k] for ep in episodes], dim=0)
						td_batch = TensorDict(batched, batch_size=(num_eps, ep_len))
					else:
						raise ValueError('Unrecognized buffer_data layout; cannot reconstruct episodes')
				else:
					raise ValueError('Unsupported buffer_data type for reconstruction')

				# Initialize buffer using the first episode shape if not done
				if not hasattr(self, '_buffer'):
					self._buffer = self._init(td_batch[0])

				# Reset internal counter and load through public API to correctly set internal flags
				self._num_eps = 0
				self.load(td_batch)
				loaded = True
			except Exception as e:
				print(f'Could not reconstruct batched TensorDict from checkpoint, falling back to direct restore: {e}')
				# Fallback: try direct assignment as before (may require setting internal flags)
				try:
					self._buffer._storage._storage = data
					if hasattr(self._buffer._storage, '_initialized'):
						self._buffer._storage._initialized = True
					if hasattr(self._buffer._storage, 'initialized'):
						self._buffer._storage.initialized = True
				except Exception as e2:
					print(f'Fallback direct restore failed: {e2}')
					return False

			# Final consistency: ensure num_eps matches checkpoint
			if loaded:
				if self._num_eps != num_eps:
					print(f'Warning: loaded {self._num_eps} episodes but checkpoint reports {num_eps}')
			else:
				# if fallback was used, ensure counter matches
				self._num_eps = num_eps
			
			print(f'Successfully loaded buffer with {self._num_eps} episodes from step {checkpoint["step"]}')
			return True
			
		except Exception as e:
			print(f'Failed to load buffer checkpoint from {filepath}: {e}')
			return False

