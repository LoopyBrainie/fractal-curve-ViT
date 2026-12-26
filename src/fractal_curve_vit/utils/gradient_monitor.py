"""梯度流诊断。

非有限值一律映射为 nan=0、正无穷=1、负无穷=-1，不做有限性分支。
范数低于 1e-8 记为死节点。统计留在张量里，hook 不读取标量。
"""

from __future__ import annotations

import torch
from torch import nn

from fractal_curve_vit.core.constants import DEAD_GRAD_NORM, GRAD_CLAMP_BOUND


def sanitize_grad(grad: torch.Tensor) -> torch.Tensor:
    """把非有限梯度映射到有限哨兵。"""
    finite = torch.nan_to_num(grad, nan=0.0, posinf=1.0, neginf=-1.0)
    return finite.clamp(-GRAD_CLAMP_BOUND, GRAD_CLAMP_BOUND)


class GradientFlowMonitor(nn.Module):
    """记录参数梯度的范数、峰值和死节点次数。"""

    def __init__(
        self,
        model: nn.Module,
        enabled: bool = True,
        capacity: int = 64,
        *,
        attach_sanitize_hooks: bool = False,
    ) -> None:
        super().__init__()
        self.model = model
        self.enabled = enabled
        self.capacity = capacity
        self.attach_sanitize_hooks = attach_sanitize_hooks
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        first_param = next(model.parameters(), None)
        buf_device = first_param.device if first_param is not None else None
        self.register_buffer("grad_norm_history", torch.zeros(capacity, device=buf_device))
        self.register_buffer("grad_max_history", torch.zeros(capacity, device=buf_device))
        self.register_buffer("grad_zero_count", torch.zeros((), dtype=torch.long, device=buf_device))
        self.register_buffer("total_samples", torch.zeros((), dtype=torch.long, device=buf_device))
        if enabled and attach_sanitize_hooks:
            self.attach()

    def attach(self) -> None:
        self.close()
        if not (self.enabled and self.attach_sanitize_hooks):
            return
        for parameter in self.model.parameters():
            if parameter.requires_grad:
                self._hooks.append(parameter.register_hook(sanitize_grad))

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def record(self) -> None:
        for parameter in self.model.parameters():
            if parameter.grad is None or parameter.grad.numel() == 0:
                continue
            cleaned = sanitize_grad(parameter.grad).detach()
            norm = cleaned.norm().to(device=self.grad_norm_history.device, dtype=self.grad_norm_history.dtype)
            peak = cleaned.abs().max().to(device=self.grad_max_history.device, dtype=self.grad_max_history.dtype)
            slot = self.total_samples % self.capacity
            self.grad_norm_history[slot] = norm
            self.grad_max_history[slot] = peak
            self.grad_zero_count += (norm < DEAD_GRAD_NORM).to(dtype=torch.long)
            self.total_samples += 1

    def generate_table(self) -> dict[str, torch.Tensor]:
        ratio = self.grad_zero_count.to(dtype=torch.float32) / self.total_samples.clamp(min=1).to(
            dtype=torch.float32
        )
        return {
            "grad_norm_history": self.grad_norm_history,
            "grad_max_history": self.grad_max_history,
            "grad_zero_count": self.grad_zero_count,
            "total_samples": self.total_samples,
            "zero_grad_ratio": ratio,
        }


__all__ = ["GradientFlowMonitor", "sanitize_grad"]
