"""数值稳定的 softplus。

输出上界是 ``SCALE_CLAMP_BOUND``。大于等于该上界时不再计算 ``exp``，
避免 FP16 溢出。源注释里的 ``softplus(15) ≈ 1e-6`` 不成立，没有采用。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from fractal_curve_vit.core.constants import SCALE_CLAMP_BOUND


class SafeSoftplus(nn.Module):
    """``min(softplus(x), threshold)``，默认 threshold 是 15。"""

    def __init__(self, threshold: float = SCALE_CLAMP_BOUND) -> None:
        super().__init__()
        self.threshold = threshold

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        safe = values.clamp(max=self.threshold)
        return F.softplus(safe).clamp(max=self.threshold)


# 文档 §5.1.4 的诊断计数器。训练器侧记账，不在模型 forward 热路径。
_DEFAULT_NAN_FIX_SCOPES = ("safe_softplus", "nan_grad_hooks")
_nan_fix_counter: dict[str, int] = {scope: 0 for scope in _DEFAULT_NAN_FIX_SCOPES}


def increment_nan_fix(scope: str, count: int = 1) -> None:
    """递增某个修复来源的计数。未知来源按文档语义新建。"""
    _nan_fix_counter[scope] = _nan_fix_counter.get(scope, 0) + count


def get_nan_fix_count() -> dict[str, int]:
    """返回计数快照（副本，调用方修改不影响内部状态）。"""
    return dict(_nan_fix_counter)


def reset_nan_fix_count() -> None:
    """恢复到文档默认的两个零计数键。"""
    _nan_fix_counter.clear()
    _nan_fix_counter.update({scope: 0 for scope in _DEFAULT_NAN_FIX_SCOPES})


__all__ = [
    "SafeSoftplus",
    "get_nan_fix_count",
    "increment_nan_fix",
    "reset_nan_fix_count",
]
