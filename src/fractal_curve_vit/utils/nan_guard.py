"""训练器数值防御。

文档 §5.1.3 的核心判定::

    is_healthy(loss, model) -> bool
        True  = 数值健康，执行 optimizer step
        False = 拦截，跳过 optimizer step

    loss 为 None 或非有限 → 记一次 issue
    某个参数梯度 NaN/Inf → 记一次 issue
    检测到问题时返回 not (skip_on_nan and issue_count > 0)
    干净的 step 返回 True

这是训练器循环里的标量判定，位于 training/callbacks，不在模型热路径，
所以返回 Python bool、按需 host 同步是合法的。loss 只做单次 isfinite 扫描。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class NaNGuard:
    """loss + 梯度的 NaN/Inf 判定与 skip 决策。"""

    def __init__(
        self,
        model: nn.Module | None = None,
        skip_on_nan: bool = True,
        check_frequency: int = 1,
    ) -> None:
        if check_frequency < 1:
            raise ValueError(f"check_frequency must be positive, got {check_frequency}")
        self.model = model
        self.skip_on_nan = skip_on_nan
        self.check_frequency = check_frequency
        self.step_count = 0
        self.issue_count = 0
        self.nan_count = 0
        self.inf_count = 0

    def _skip_decision(self) -> bool:
        return not (self.skip_on_nan and self.issue_count > 0)

    def is_healthy(self, loss: Tensor | None, model: nn.Module | None = None) -> bool:
        """True = 执行 step，False = 跳过 step。"""
        target = model if model is not None else self.model
        self.step_count += 1
        if self.step_count % self.check_frequency != 0:
            return True

        if loss is None or not torch.isfinite(loss.detach()).all().item():
            self.issue_count += 1
            if loss is not None:
                detached = loss.detach()
                if torch.isnan(detached).any().item():
                    self.nan_count += 1
                if torch.isinf(detached).any().item():
                    self.inf_count += 1
            return self._skip_decision()

        if target is not None:
            grads = [param.grad for param in target.parameters() if param.grad is not None]
            if grads:
                all_finite = torch.stack(
                    [torch.isfinite(g).all() for g in grads]
                ).all().item()
                if not all_finite:
                    for grad in grads:
                        if torch.isnan(grad).any().item():
                            self.nan_count += 1
                            self.issue_count += 1
                            return self._skip_decision()
                        if torch.isinf(grad).any().item():
                            self.inf_count += 1
                            self.issue_count += 1
                            return self._skip_decision()

        return True


__all__ = ["NaNGuard"]
