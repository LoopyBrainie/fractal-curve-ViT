"""R12 辅助损失（A4 树一致性 + 活跃深度区间均衡）。

    L_tree = mean( max(0, child_score − parent_score)² )   # A4：子超过父才违反
    Q_uniform(d) = 1 / (d_max − d_min + 1)
    Q_geometric(d) = 4^{-d} / Σ_{l=d_min}^{d_max} 4^{-l}
    L_skew = KL(P_soft ‖ Q)
    L_R12  = λ_tree·L_tree + λ_skew·L_skew

系数为固定 FP32 非负超参（默认 0.10 / 0.10），不进入优化器参数，避免无约束
参数在梯度下降中被单调推向负值。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.constants import R12_LAMBDA_SKEW, R12_LAMBDA_TREE
from fractal_curve_vit.core.measure_auxiliary_loss import (
    R12AuxLoss,
    balanced_prior,
    soft_depth_distribution,
)


def test_l_tree_penalizes_child_exceeding_parent_not_reverse() -> None:
    loss = R12AuxLoss()
    parent = torch.tensor([1.0, 5.0])
    child = torch.tensor([3.0, 2.0])
    torch.testing.assert_close(loss.compute_l_tree(parent, child), torch.tensor(2.0))
    assert not torch.isclose(loss.compute_l_tree(parent, child), torch.tensor(4.5))


def test_l_tree_zero_when_children_below_parents() -> None:
    loss = R12AuxLoss()
    parent = torch.tensor([5.0, 5.0])
    child = torch.tensor([1.0, 5.0])
    torch.testing.assert_close(loss.compute_l_tree(parent, child), torch.tensor(0.0))


def test_balanced_prior_uniform_and_geometric_active_range() -> None:
    qu = balanced_prior(4, min_level=1, prior_type="uniform")
    assert qu.shape == (4,)
    torch.testing.assert_close(qu, torch.full((4,), 0.25), atol=1e-6, rtol=1e-6)

    qg = balanced_prior(2, min_level=0, prior_type="geometric")
    raw = torch.tensor([1.0, 0.25, 0.0625])
    torch.testing.assert_close(qg, raw / raw.sum(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(qg.sum(), torch.tensor(1.0), atol=1e-6, rtol=0)

    qg_active = balanced_prior(4, min_level=1, prior_type="geometric")
    raw_active = torch.tensor([0.25, 0.0625, 0.015625, 0.00390625])
    torch.testing.assert_close(qg_active, raw_active / raw_active.sum(), atol=1e-6, rtol=1e-6)


def test_l_skew_zero_when_distribution_equals_prior() -> None:
    loss = R12AuxLoss(min_level=1, prior_type="uniform")
    q = balanced_prior(4, min_level=1, prior_type="uniform")
    torch.testing.assert_close(loss.compute_l_skew(q), torch.tensor(0.0), atol=1e-6, rtol=0)

    loss_geo = R12AuxLoss(min_level=0, prior_type="geometric")
    qg = balanced_prior(3, min_level=0, prior_type="geometric")
    torch.testing.assert_close(loss_geo.compute_l_skew(qg), torch.tensor(0.0), atol=1e-6, rtol=0)


def test_l_skew_positive_when_concentrated() -> None:
    loss = R12AuxLoss()
    concentrated = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert loss.compute_l_skew(concentrated) > 0


def test_coefficients_are_fixed_positive_and_not_parameters() -> None:
    loss = R12AuxLoss()
    assert list(loss.parameters()) == []
    torch.testing.assert_close(loss.alpha_tree, torch.tensor(R12_LAMBDA_TREE))
    torch.testing.assert_close(loss.alpha_skew, torch.tensor(R12_LAMBDA_SKEW))
    assert R12_LAMBDA_TREE == 0.10 and R12_LAMBDA_SKEW == 0.10


def test_total_is_weighted_sum_and_soft_depth_is_differentiable() -> None:
    loss = R12AuxLoss(min_level=1, prior_type="uniform")
    parent = torch.tensor([1.0], requires_grad=True)
    child = torch.tensor([3.0], requires_grad=True)
    soft_probs = torch.tensor([[0.8, 0.1, 0.05, 0.05]], requires_grad=True)
    depths = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    p_soft = soft_depth_distribution(soft_probs, depths, max_level=4, min_level=1)
    assert p_soft.shape == (4,)
    total = loss(parent, child, p_soft)
    expected = loss.alpha_tree * loss.compute_l_tree(parent, child) + loss.alpha_skew * loss.compute_l_skew(p_soft)
    torch.testing.assert_close(total, expected)
    total.backward()
    assert parent.grad is not None and torch.isfinite(parent.grad).all()
    assert child.grad is not None and torch.isfinite(child.grad).all()
    assert soft_probs.grad is not None and soft_probs.grad.abs().sum() > 0


def test_l_tree_empty_edges_returns_zero() -> None:
    loss = R12AuxLoss()
    empty = torch.empty(2, 0)
    out = loss.compute_l_tree(empty, empty, edge_mask=None)
    assert torch.isfinite(out)
    assert out.item() == 0.0
