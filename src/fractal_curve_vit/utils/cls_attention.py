"""CLS 对各深度的注意力质量。诊断量，不进入注意力 forward。

    A_depth(d) = Σ_{j: depth(j)=d} A[0, j]
    link_broken = A_depth(0) < 0.20

depth < 0 的 padding 不进入求和。历史写入预分配 buffer，读取时才填充诊断字典。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from fractal_curve_vit.core.constants import DEPTH0_THRESHOLD
from fractal_curve_vit.utils.lazy_diagnostics import LazyDiagnostics


@dataclass
class CLSDepthAttentionResult:
    """一次 CLS 深度注意力汇总。``link_broken`` 保持为布尔张量。"""

    depth_mass: torch.Tensor
    link_broken: torch.Tensor


def compute_cls_depth_attention(
    attention: torch.Tensor,
    depths: torch.Tensor,
    max_level: int,
    threshold: float = DEPTH0_THRESHOLD,
) -> CLSDepthAttentionResult:
    """由 CLS 查询行和深度标签得到每个深度的注意力质量。"""
    cls_row = attention[:, 0, :]
    valid = depths >= 0
    index = depths.clamp(min=0, max=max_level)
    bins = F.one_hot(index, num_classes=max_level + 1).to(dtype=cls_row.dtype)
    bins = bins * valid.unsqueeze(-1).to(dtype=cls_row.dtype)
    depth_mass = torch.einsum("bn,bnd->bd", cls_row, bins)
    return CLSDepthAttentionResult(
        depth_mass=depth_mass,
        link_broken=depth_mass[:, 0] < threshold,
    )


class CLSAttentionTracker(nn.Module):
    """把 CLS 深度质量记进环形 buffer。访问 diagnostics 时才组诊断字典。"""

    def __init__(self, max_level: int, capacity: int = 8, threshold: float = DEPTH0_THRESHOLD) -> None:
        super().__init__()
        self.max_level = max_level
        self.capacity = capacity
        self.threshold = threshold
        self.register_buffer("depth0_history", torch.zeros(capacity))
        self.register_buffer("all_depths_history", torch.zeros(capacity, max_level + 1))
        self.register_buffer("history_count", torch.zeros((), dtype=torch.long))
        self.diagnostics = LazyDiagnostics(self)
        self._filled: bool | dict = False

    def record(self, attention: torch.Tensor, depths: torch.Tensor) -> CLSDepthAttentionResult:
        result = compute_cls_depth_attention(
            attention, depths, self.max_level, self.threshold
        )
        slot = self.history_count % self.capacity
        latest_mass = result.depth_mass.detach().mean(dim=0).to(
            device=self.depth0_history.device, dtype=self.depth0_history.dtype
        )
        self.depth0_history[slot] = latest_mass[0]
        self.all_depths_history[slot] = latest_mass
        self.history_count += 1
        self._latest = result
        self._filled = False
        self.diagnostics._filled = False
        return result

    def _fill_lazy_diagnostics(self, target: LazyDiagnostics) -> None:
        last_slot = (self.history_count - 1).clamp(min=0) % self.capacity
        depth0 = self.depth0_history[last_slot]
        filled = {
            "depth0": depth0,
            "link_broken": depth0 < self.threshold,
        }
        target._filled = filled
        self._filled = filled

    def _ensure_filled(self) -> None:
        self.diagnostics._ensure_filled()


__all__ = [
    "CLSAttentionTracker",
    "CLSDepthAttentionResult",
    "compute_cls_depth_attention",
]
