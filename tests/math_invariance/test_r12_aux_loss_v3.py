"""R12 辅助损失（A4 树一致性 + 深度均衡）。

公式取 best-practice §14.12（用户裁定），系数初值取 INVARIANTS R12_LAMBDA=0.10
且可学习（设计要求）。

    L_tree = mean( max(0, child_score − parent_score)² )   # A4：子超过父才违反
    Q_balanced(d) = 4^{-d} / Σ_{l=0}^{L} 4^{-l}
    L_skew = KL(P_batch ‖ Q_balanced)
    L_R12  = α_tree·L_tree + α_skew·L_skew

源 measure_auxiliary_loss.py 把 hinge 写成 parent−child（符号反），且系数固定不可学习；
这两处按 §14.12 与用户裁定纠正。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.constants import R12_LAMBDA_SKEW, R12_LAMBDA_TREE
from fractal_curve_vit.core.measure_auxiliary_loss import R12AuxLoss, balanced_prior


def test_l_tree_penalizes_child_exceeding_parent_not_reverse() -> None:
    loss = R12AuxLoss()
    parent = torch.tensor([1.0, 5.0])
    child = torch.tensor([3.0, 2.0])
    # child>parent: (3-1)^2=4; child<parent: 0. mean=2.
    torch.testing.assert_close(loss.compute_l_tree(parent, child), torch.tensor(2.0))
    # 源 bug（parent-child）会给 (1-3→0, 5-2→9)/2=4.5，必须不同。
    assert not torch.isclose(loss.compute_l_tree(parent, child), torch.tensor(4.5))


def test_l_tree_zero_when_children_below_parents() -> None:
    loss = R12AuxLoss()
    parent = torch.tensor([5.0, 5.0])
    child = torch.tensor([1.0, 5.0])
    torch.testing.assert_close(loss.compute_l_tree(parent, child), torch.tensor(0.0))


def test_balanced_prior_is_geometric_series() -> None:
    q = balanced_prior(2)
    raw = torch.tensor([1.0, 0.25, 0.0625])
    torch.testing.assert_close(q, raw / raw.sum(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(q.sum(), torch.tensor(1.0), atol=1e-6, rtol=0)


def test_l_skew_zero_when_distribution_equals_prior() -> None:
    loss = R12AuxLoss()
    q = balanced_prior(3)
    torch.testing.assert_close(loss.compute_l_skew(q), torch.tensor(0.0), atol=1e-6, rtol=0)


def test_l_skew_positive_when_concentrated() -> None:
    loss = R12AuxLoss()
    concentrated = torch.tensor([1.0, 0.0, 0.0, 0.0])
    assert loss.compute_l_skew(concentrated) > 0


def test_coefficients_are_learnable_and_init_to_invariants() -> None:
    loss = R12AuxLoss()
    assert isinstance(loss.alpha_tree, torch.nn.Parameter)
    assert isinstance(loss.alpha_skew, torch.nn.Parameter)
    torch.testing.assert_close(loss.alpha_tree.detach(), torch.tensor(R12_LAMBDA_TREE))
    torch.testing.assert_close(loss.alpha_skew.detach(), torch.tensor(R12_LAMBDA_SKEW))
    assert R12_LAMBDA_TREE == 0.10 and R12_LAMBDA_SKEW == 0.10


def test_total_is_weighted_sum_and_gradients_flow_to_coefficients() -> None:
    loss = R12AuxLoss()
    parent = torch.tensor([1.0])
    child = torch.tensor([3.0])
    p = torch.tensor([0.5, 0.3, 0.2])
    total = loss(parent, child, p)
    expected = loss.alpha_tree * loss.compute_l_tree(parent, child) + loss.alpha_skew * loss.compute_l_skew(p)
    torch.testing.assert_close(total, expected)
    total.backward()
    assert loss.alpha_tree.grad is not None
    assert loss.alpha_skew.grad is not None
