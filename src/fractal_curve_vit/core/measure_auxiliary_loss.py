"""R12 辅助损失（A4 树一致性 + 深度均衡）。

公式取 best-practice §14.12，系数初值取 INVARIANTS R12_LAMBDA 且可学习::

    L_tree = mean( max(0, child_score − parent_score)² )
    Q_balanced(d) = 4^{-d} / Σ_{l=0}^{L} 4^{-l}
    L_skew = KL(P_batch ‖ Q_balanced)
    L_R12  = α_tree·L_tree + α_skew·L_skew

A4 语义：父节点若有子被选中则须保持活跃，故子分数超过父分数才产生惩罚。
源 measure_auxiliary_loss.py 的 hinge 写成 parent−child（符号反）、系数固定，
此处按 §14.12 与用户裁定纠正：child−parent，系数为可学习参数。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from fractal_curve_vit.core.constants import EPS, R12_LAMBDA_SKEW, R12_LAMBDA_TREE


def balanced_prior(max_level: int, device: torch.device | None = None) -> Tensor:
    """几何先验 ``Q_balanced(d) = 4^{-d} / Σ_{l=0}^{max_level} 4^{-l}``。"""
    depths = torch.arange(max_level + 1, dtype=torch.float32, device=device)
    raw = torch.exp2(-2.0 * depths)
    return raw / raw.sum()


def batch_depth_distribution(depths: Tensor, max_level: int) -> Tensor:
    """``P_batch(d)``：有效深度的归一化直方图，``[max_level+1]``。

    padding（depth<0）不计入；全 padding 时返回零向量。纯张量，无 host 同步。
    """
    valid = depths >= 0
    index = depths.clamp(0, max_level)
    bins = torch.nn.functional.one_hot(index, num_classes=max_level + 1).to(dtype=torch.float32)
    counts = (bins * valid.unsqueeze(-1).to(dtype=torch.float32)).sum(dim=tuple(range(depths.ndim)))
    return counts / counts.sum().clamp(min=EPS)


class R12AuxLoss(nn.Module):
    """``α_tree·L_tree + α_skew·L_skew``，α 可学习，初值取 R12_LAMBDA。"""

    def __init__(self) -> None:
        super().__init__()
        self.alpha_tree = nn.Parameter(torch.tensor(R12_LAMBDA_TREE))
        self.alpha_skew = nn.Parameter(torch.tensor(R12_LAMBDA_SKEW))

    def compute_l_tree(self, parent_logits: Tensor, child_logits: Tensor) -> Tensor:
        """A4 squared hinge：子超过父才惩罚，``mean(max(0, child − parent)²)``。"""
        violation = torch.relu(child_logits - parent_logits)
        return violation.pow(2).mean()

    def compute_l_skew(self, depth_distribution: Tensor) -> Tensor:
        """``KL(P ‖ Q_balanced)``，P=Q 时为 0；P(d)=0 的项按 0·log0=0 处理。"""
        p = depth_distribution.flatten().to(dtype=torch.float32)
        q = balanced_prior(p.shape[0] - 1, device=p.device)
        q_safe = q.clamp(min=EPS)
        terms = torch.where(p > 0, p * (torch.log(p.clamp(min=EPS)) - torch.log(q_safe)), torch.zeros_like(p))
        return terms.sum()

    def forward(
        self,
        parent_logits: Tensor,
        child_logits: Tensor,
        depth_distribution: Tensor,
    ) -> Tensor:
        return self.alpha_tree * self.compute_l_tree(parent_logits, child_logits) + self.alpha_skew * self.compute_l_skew(depth_distribution)


__all__ = ["R12AuxLoss", "balanced_prior", "batch_depth_distribution"]
