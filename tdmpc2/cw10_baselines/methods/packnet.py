"""PackNet masking aligned with the official Continual World implementation."""

from typing import Dict, Iterable, Tuple

import torch


class PackNetMasker:
    """PackNet owner masks for actor parameters.

    Official Continual World PackNet manages actor common parameters by default.
    For multi-head networks, task-specific heads are not masked; only the shared
    trunk is packed. Linear kernel weights get an owner tensor, while biases and
    normalization parameters are frozen after the first task.
    """

    def __init__(self, num_tasks: int, regularize_critic: bool = False):
        if regularize_critic:
            raise ValueError("PackNet critic regularization is not implemented for the PyTorch baseline")
        self.num_tasks = int(num_tasks)
        self.current_task_idx = 0
        self.current_view = -1
        self.freeze_biases_and_normalization = False
        self.owner: Dict[str, torch.Tensor] = {}
        self.saved_variables: Dict[str, torch.Tensor] = {}
        self.managed_names = set()
        self._initialized = False

    @staticmethod
    def _managed_parameters(module: torch.nn.Module) -> Iterable[Tuple[str, torch.nn.Parameter]]:
        multihead = int(getattr(module, "num_heads", 1)) > 1
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            if multihead and not name.startswith("net."):
                continue
            yield name, param

    @staticmethod
    def _is_kernel_parameter(param: torch.nn.Parameter) -> bool:
        return param.ndim >= 2

    def _ensure_state(self, module: torch.nn.Module):
        if self._initialized:
            return
        for name, param in self._managed_parameters(module):
            self.managed_names.add(name)
            if self._is_kernel_parameter(param):
                self.owner[name] = torch.zeros_like(param, dtype=torch.long, device=param.device)
                self.saved_variables[name] = torch.zeros_like(param, device=param.device)
        self._initialized = True

    def set_task(self, task_idx: int):
        self.current_task_idx = int(task_idx)

    def mask_gradients(self, module: torch.nn.Module):
        self._ensure_state(module)
        task_idx = int(self.current_task_idx)
        for name, param in module.named_parameters():
            if param.grad is None or name not in self.managed_names:
                continue
            if name in self.owner:
                param.grad.mul_((self.owner[name] == task_idx).to(param.grad.dtype))
            elif self.freeze_biases_and_normalization:
                param.grad.zero_()

    @torch.no_grad()
    def prune_and_freeze(self, module: torch.nn.Module, task_idx: int):
        self._ensure_state(module)
        task_idx = int(task_idx)
        if task_idx >= self.num_tasks - 1:
            return
        if task_idx == 0:
            self.freeze_biases_and_normalization = True

        num_tasks_left = self.num_tasks - task_idx - 1
        prune_perc = float(num_tasks_left) / float(num_tasks_left + 1)
        for name, param in module.named_parameters():
            if name not in self.owner:
                continue
            owner = self.owner[name]
            current_mask = owner == task_idx
            values = param.detach().abs()[current_mask]
            if values.numel() == 0:
                continue
            sorted_values = torch.sort(values.flatten()).values
            threshold_idx = int(values.numel() * prune_perc)
            threshold_idx = min(max(threshold_idx, 0), values.numel() - 1)
            threshold = sorted_values[threshold_idx]
            keep_mask = (param.detach().abs() > threshold) | (~current_mask)
            param.mul_(keep_mask.to(param.dtype))
            owner.mul_(keep_mask.to(owner.dtype))
            owner.add_((task_idx + 1) * (~keep_mask).to(owner.dtype))

    @torch.no_grad()
    def set_view(self, module: torch.nn.Module, task_idx: int):
        self._ensure_state(module)
        task_idx = int(task_idx)
        if task_idx == self.current_view:
            return
        if task_idx == -1:
            if self.current_view != -1:
                params = dict(module.named_parameters())
                for name, saved in self.saved_variables.items():
                    params[name].copy_(saved)
            self.current_view = -1
            return

        if self.current_view != -1:
            self.set_view(module, -1)
        params = dict(module.named_parameters())
        for name, owner in self.owner.items():
            self.saved_variables[name].copy_(params[name].detach())
            params[name].mul_((owner <= task_idx).to(params[name].dtype))
        self.current_view = task_idx
