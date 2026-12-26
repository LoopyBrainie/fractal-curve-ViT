"""R12 辅助损失（A4 树一致性 + 活跃深度区间均衡）。

    L_tree = mean( max(0, child_score − parent_score)² )
    Q_uniform(d) = 1 / (d_max − d_min + 1)
    Q_geometric(d) = 4^{-d} / Σ_{l=d_min}^{d_max} 4^{-l}
    L_skew = KL(P_soft ‖ Q)
    L_R12  = λ_tree·L_tree + λ_skew·L_skew

采用固定正超参权重（默认 0.10 / 0.10），避免无约束参数对非负损失单调跌向负值。
支持固定满容量分桶 + 零维 ``active_max_t`` 纯张量掩码归一化（零 ``.item()``、零动态形状）。
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from fractal_curve_vit.core.constants import EPS, R12_LAMBDA_SKEW, R12_LAMBDA_TREE

PriorType = Literal["geometric", "uniform"]


def balanced_prior(
    max_level: int,
    min_level: int = 0,
    prior_type: PriorType = "uniform",
    device: torch.device | None = None,
    active_max_t: Tensor | None = None,
) -> Tensor:
    """在静态桶 ``[min_level, max_level]`` 上构造归一化先验；可选按 ``active_max_t`` 掩码重归一化。"""
    if min_level < 0 or max_level < min_level:
        raise ValueError(f"Expected 0 <= min_level <= max_level, got [{min_level}, {max_level}]")
    if prior_type not in {"geometric", "uniform"}:
        raise ValueError(f"prior_type must be 'geometric' or 'uniform', got {prior_type!r}")
    depths = torch.arange(min_level, max_level + 1, dtype=torch.float32, device=device)
    if prior_type == "uniform":
        raw = torch.ones_like(depths)
    else:
        raw = torch.exp2(-2.0 * depths)
    if active_max_t is not None:
        max_t = active_max_t.to(device=depths.device, dtype=torch.float32)
        raw = raw * (depths <= max_t).to(dtype=torch.float32)
    return raw / raw.sum().clamp(min=EPS)


def batch_depth_distribution(depths: Tensor, max_level: int) -> Tensor:
    """``P_batch(d)``：有效深度的离散归一化直方图，``[max_level+1]``。

    padding（depth<0）不计入；全 padding 时返回零向量。纯张量，无 host 同步。
    """
    valid = depths >= 0
    index = depths.clamp(0, max_level)
    bins = F.one_hot(index, num_classes=max_level + 1).to(dtype=torch.float32)
    counts = (bins * valid.unsqueeze(-1).to(dtype=torch.float32)).sum(dim=tuple(range(depths.ndim)))
    return counts / counts.sum().clamp(min=EPS)


def soft_depth_distribution(
    soft_probs: Tensor,
    depths: Tensor,
    max_level: int,
    min_level: int = 0,
    active_max_t: Tensor | None = None,
    active_cand_mask: Tensor | None = None,
) -> Tensor:
    """``P_soft(d)``：静态满容量桶 ``[min_level, max_level]`` 上的可微软深度分布。"""
    if min_level < 0 or max_level < min_level:
        raise ValueError(f"Expected 0 <= min_level <= max_level, got [{min_level}, {max_level}]")
    if soft_probs.shape != depths.shape:
        raise ValueError(
            f"soft_probs and depths must share a shape, got {tuple(soft_probs.shape)} and {tuple(depths.shape)}"
        )
    valid = (depths >= min_level) & (depths <= max_level)
    if active_max_t is not None:
        valid = valid & (depths <= active_max_t.to(device=depths.device, dtype=depths.dtype))
    if active_cand_mask is not None:
        mask = active_cand_mask.to(device=depths.device, dtype=torch.bool)
        if mask.ndim == 1 and depths.ndim == 2:
            mask = mask.unsqueeze(0)
        valid = valid & mask
    num_bins = max_level - min_level + 1
    index = (depths - min_level).clamp(0, num_bins - 1).to(dtype=torch.long)
    bins = F.one_hot(index, num_classes=num_bins).to(dtype=torch.float32)
    weights = soft_probs.to(dtype=torch.float32) * valid.to(dtype=torch.float32)
    counts = (bins * weights.unsqueeze(-1)).sum(dim=tuple(range(depths.ndim)))
    return counts / counts.sum().clamp(min=EPS)


class R12AuxLoss(nn.Module):
    """``λ_tree·L_tree + λ_skew·L_skew``，固定 FP32 非负权重。"""

    def __init__(
        self,
        lambda_tree: float = R12_LAMBDA_TREE,
        lambda_skew: float = R12_LAMBDA_SKEW,
        min_level: int = 0,
        prior_type: PriorType = "uniform",
    ) -> None:
        super().__init__()
        if lambda_tree < 0 or lambda_skew < 0:
            raise ValueError(
                f"lambda_tree and lambda_skew must be non-negative, got {lambda_tree}, {lambda_skew}"
            )
        if min_level < 0:
            raise ValueError(f"min_level must be non-negative, got {min_level}")
        if prior_type not in {"geometric", "uniform"}:
            raise ValueError(f"prior_type must be 'geometric' or 'uniform', got {prior_type!r}")
        self.register_buffer(
            "_lambda_tree", torch.tensor(float(lambda_tree), dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "_lambda_skew", torch.tensor(float(lambda_skew), dtype=torch.float32), persistent=False
        )
        self.min_level = min_level
        self.prior_type: PriorType = prior_type

    @property
    def alpha_tree(self) -> Tensor:
        """只读兼容属性，返回固定正权重 ``λ_tree``。"""
        return self._lambda_tree

    @property
    def alpha_skew(self) -> Tensor:
        """只读兼容属性，返回固定正权重 ``λ_skew``。"""
        return self._lambda_skew

    def compute_l_tree(
        self,
        parent_logits: Tensor,
        child_logits: Tensor,
        edge_mask: Tensor | None = None,
    ) -> Tensor:
        """A4 squared hinge（FP32）：支持可选 ``edge_mask`` 掩码均值（防全 False 除零）。"""
        violation = torch.relu(
            child_logits.to(dtype=torch.float32) - parent_logits.to(dtype=torch.float32)
        )
        sq = violation.pow(2)
        if edge_mask is None:
            if sq.numel() == 0:
                return sq.new_zeros(())
            return sq.mean()
        mask = edge_mask.to(device=sq.device, dtype=torch.float32)
        if mask.ndim == 1 and sq.ndim == 2:
            mask = mask.unsqueeze(0).expand_as(sq)
        return (sq * mask).sum() / mask.sum().clamp(min=1.0)

    def compute_l_skew(
        self,
        depth_distribution: Tensor,
        min_level: int | None = None,
        prior_type: PriorType | None = None,
        active_max_t: Tensor | None = None,
    ) -> Tensor:
        """``KL(P ‖ Q)``（FP32），支持 ``active_max_t`` 掩码重归一化。"""
        p = depth_distribution.flatten().to(dtype=torch.float32)
        m = self.min_level if min_level is None else min_level
        pt = self.prior_type if prior_type is None else prior_type
        max_lv = m + p.shape[0] - 1
        q = balanced_prior(
            max_lv, min_level=m, prior_type=pt, device=p.device, active_max_t=active_max_t
        )
        q_safe = q.clamp(min=EPS)
        active = p > 0
        if active_max_t is not None:
            levels = torch.arange(m, max_lv + 1, device=p.device, dtype=torch.float32)
            active = active & (levels <= active_max_t.to(device=p.device, dtype=torch.float32))
        terms = torch.where(
            active, p * (torch.log(p.clamp(min=EPS)) - torch.log(q_safe)), torch.zeros_like(p)
        )
        return terms.sum()

    def forward(
        self,
        parent_logits: Tensor,
        child_logits: Tensor,
        depth_distribution: Tensor,
        *,
        active_max_t: Tensor | None = None,
        edge_mask: Tensor | None = None,
    ) -> Tensor:
        return (
            self._lambda_tree * self.compute_l_tree(parent_logits, child_logits, edge_mask=edge_mask)
            + self._lambda_skew * self.compute_l_skew(depth_distribution, active_max_t=active_max_t)
        )


__all__ = [
    "PriorType",
    "R12AuxLoss",
    "balanced_prior",
    "batch_depth_distribution",
    "soft_depth_distribution",
]
