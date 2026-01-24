import torch
from torch.nn import Buffer


class RunningScale(torch.nn.Module):
	"""Running trimmed scale estimator."""

	def __init__(self, cfg):
		super().__init__()
		self.cfg = cfg
		self.value = Buffer(torch.ones(1, dtype=torch.float32, device=torch.device('cuda:0')))
		self._percentiles = Buffer(torch.tensor([5, 95], dtype=torch.float32, device=torch.device('cuda:0')))

	def state_dict(self):
		return dict(value=self.value, percentiles=self._percentiles)

	def load_state_dict(self, state_dict):
		self.value.copy_(state_dict['value'])
		self._percentiles.copy_(state_dict['percentiles'])

	def _positions(self, x_shape):
		positions = self._percentiles * (x_shape-1) / 100 # get two numbers here
		floored = torch.floor(positions) # set to int
		ceiled = floored + 1
		ceiled = torch.where(ceiled > x_shape - 1, x_shape - 1, ceiled)
		weight_ceiled = positions-floored
		weight_floored = 1.0 - weight_ceiled
		return floored.long(), ceiled.long(), weight_floored.unsqueeze(1), weight_ceiled.unsqueeze(1)

	def _percentile(self, x):
		x_dtype, x_shape = x.dtype, x.shape
		x = x.flatten(1, x.ndim-1)
		in_sorted = torch.sort(x, dim=0).values
		floored, ceiled, weight_floored, weight_ceiled = self._positions(x.shape[0])
		d0 = in_sorted[floored] * weight_floored
		d1 = in_sorted[ceiled] * weight_ceiled
		return (d0+d1).reshape(-1, *x_shape[1:]).to(x_dtype)

	def update(self, x):
		percentiles = self._percentile(x.detach()) # percentiles contains two values, percentiles[0]: 5% and percentiles[1]: 95%
		value = torch.clamp(percentiles[1] - percentiles[0], min=1.)
		self.value.data.lerp_(value, self.cfg.tau) # ema update

	def forward(self, x, update=False):
		if update:
			self.update(x)
		return x / self.value

	def __repr__(self):
		return f'RunningScale(S: {self.value})'


# 假设 Buffer 是一个简单的包装类，或者直接使用 nn.Parameter(..., requires_grad=False)
# class Buffer(nn.Module):
#     def __init__(self, data):
#         super().__init__()
#         self.register_buffer('data', data)
#     def copy_(self, other):
#         self.data.copy_(other)
#     def __repr__(self):
#         return repr(self.data)

class MultiTaskRunningScale(torch.nn.Module):
    """适配多任务混合 Batch 的运行缩放器"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.num_tasks = len(cfg.tasks)
        self.value = Buffer(torch.ones(self.num_tasks, dtype=torch.float32, device=torch.device('cuda:0')))
        self._percentiles = Buffer(torch.tensor([5, 95], dtype=torch.float32, device=torch.device('cuda:0')))

    def _positions(self, x_shape):
        # x_shape 这里的输入是每个子任务对应的样本数
        positions = self._percentiles * (x_shape - 1) / 100
        floored = torch.floor(positions)
        ceiled = floored + 1
        ceiled = torch.where(ceiled > x_shape - 1, x_shape - 1, ceiled)
        weight_ceiled = positions - floored
        weight_floored = 1.0 - weight_ceiled
        return floored.long(), ceiled.long(), weight_floored.unsqueeze(1), weight_ceiled.unsqueeze(1)

    def _percentile(self, x):
        """计算单个子任务数据的分位数"""
        x_dtype, x_shape = x.dtype, x.shape
        x = x.flatten(1, x.ndim - 1)
        in_sorted = torch.sort(x, dim=0).values
        floored, ceiled, weight_floored, weight_ceiled = self._positions(x.shape[0])
        d0 = in_sorted[floored] * weight_floored
        d1 = in_sorted[ceiled] * weight_ceiled
        return (d0 + d1).reshape(-1, *x_shape[1:]).to(x_dtype)

    def update(self, x, task):
        """
        根据混合任务 Batch 更新统计量
        Args:
            x (torch.Tensor): Q 值, 形状 (ensemble, batch, 1) 或 (batch, 1)
            task (torch.Tensor): 任务索引, 形状 (batch,)
        """
        if x.ndim == 3:
            x = x.mean(0)
            
        unique_tasks = task.unique()
        for t in unique_tasks:
            t_id = t.item()
            mask = (task == t)
            x_task = x[mask]
            
            percentiles = self._percentile(x_task.detach())
            new_value = torch.clamp(percentiles[1] - percentiles[0], min=1.)
            self.value.data[t_id] = torch.lerp(self.value.data[t_id], new_value, self.cfg.tau)

    def forward(self, x, task, update=False):
        """
        Args:
            x (torch.Tensor): 输入, 形状 (ensemble, batch, 1)
            task (torch.Tensor): 任务索引, 形状 (batch,)
        """
        if update:
            self.update(x, task)
            
        selected_scales = self.value.data[task]
        
        # shape of x: (num_q, batch, 1)
        return x / selected_scales.view(1, -1, 1)

    def __repr__(self):
        return f'MultiTaskRunningScale(num_tasks={self.num_tasks})'