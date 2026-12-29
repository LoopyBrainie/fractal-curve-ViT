"""Stage 2 数学不变性门禁：前缀闭合、预算守恒、边界短路、A2 零翻转与 IFT gradcheck。"""

from __future__ import annotations

import torch

from fractal_curve_vit.models.hilbert_splitter import (
    HilbertOptimalSplitter,
    _SafeguardedNewtonBisectionIFT,
    attach_ste2c_counterfactual,
)
from fractal_curve_vit.models.quadtree_candidates import QuadtreeCandidateGrid


def _assert_prefix_closed(is_split: torch.Tensor, grid: QuadtreeCandidateGrid) -> None:
    for b in range(is_split.shape[0]):
        s = is_split[b]
        for idx in range(grid.num_internal):
            p = int(grid.internal_parent_idx[idx].item())
            if p >= 0 and bool(s[idx].item()):
                assert bool(s[p].item()), f"Prefix closure violated: child={idx}, parent={p}"


def test_constructive_prefix_closure_and_area_conservation() -> None:
    torch.manual_seed(0)
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    splitter = HilbertOptimalSplitter(k=64, m_budget=20)
    splitter.eval()
    raw_scores = torch.randn(4, grid.num_candidates)
    dec = splitter(raw_scores, grid)

    assert dec.selected_idx.shape == (4, 64)
    assert dec.leaf_depths.shape == (4, 64)
    assert (dec.leaf_depths >= 1).all()
    _assert_prefix_closed(dec.is_split, grid)
    assert (dec.is_split.sum(dim=-1) == 20).all()

    area = torch.exp2(-2.0 * dec.leaf_depths.to(torch.float64)).sum(dim=-1)
    assert torch.allclose(area, torch.ones_like(area), atol=1e-12)

    # 严格 Hilbert 升序
    ranks = grid.hilbert_rank[dec.selected_idx]
    assert (ranks[:, 1:] > ranks[:, :-1]).all()


def test_boundary_short_circuit_m0_and_m_full() -> None:
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    splitter = HilbertOptimalSplitter(k=64, m_budget=20)
    splitter.eval()
    scores = torch.randn(2, grid.num_candidates)

    # m_eff == 0 -> 全 False 硬掩码，4 个有效叶 + 60 个 -1 padding
    dec0 = splitter(scores, grid, m_eff=0)
    assert not dec0.is_split.any()
    assert (dec0.p_split == 0.0).all()
    assert ((dec0.leaf_depths >= 1).sum(dim=-1) == 4).all()
    assert ((dec0.leaf_depths == -1).sum(dim=-1) == 60).all()

    # m_eff == N_active (84) -> 全 True 硬掩码
    splitter_full = HilbertOptimalSplitter(k=256, m_budget=84)
    splitter_full.eval()
    dec_full = splitter_full(scores, grid, m_eff=84)
    assert dec_full.is_split.all()
    assert (dec_full.p_split == 1.0).all()
    assert (dec_full.leaf_depths == 4).all()


def test_eval_zero_flip_across_newton_tau_a2() -> None:
    """A2 确定性：eval() 下改变 newton_tau (1.0 vs 0.3)，硬 Top-m 树翻转率严格 0.0%。"""
    torch.manual_seed(7)
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    splitter = HilbertOptimalSplitter(k=64, m_budget=20)
    splitter.eval()
    scores = torch.randn(8, grid.num_candidates)

    splitter.set_schedule(newton_tau=1.0, noise_scale=0.0)
    dec_hi = splitter(scores, grid)
    splitter.set_schedule(newton_tau=0.3, noise_scale=0.0)
    dec_lo = splitter(scores, grid)

    assert torch.equal(dec_hi.is_split, dec_lo.is_split)
    assert torch.equal(dec_hi.selected_idx, dec_lo.selected_idx)


def test_newton_ift_backward_finite_and_balanced() -> None:
    """IFT 反向零求和守恒（∑ ∂L/∂ℓ_u = 0 for constant g）。"""
    torch.manual_seed(1)
    l_split = (-torch.rand(3, 84) * 3.0).requires_grad_(True)
    active = torch.ones(84, dtype=torch.bool)
    m_eff = torch.tensor(20, dtype=torch.long)
    tau = torch.tensor(0.5, dtype=torch.float32)

    p = _SafeguardedNewtonBisectionIFT.apply(l_split, m_eff, active, tau)
    assert torch.allclose(p.sum(dim=-1), torch.full((3,), 20.0), atol=1e-2)
    # 常数上游梯度下，预算约束 ∑p = m 给出 ∑ ∂L/∂ℓ = 0
    loss = p.sum()
    loss.backward()
    assert l_split.grad is not None
    assert torch.isfinite(l_split.grad).all()
    assert l_split.grad.abs().max().item() < 1e-5


def test_ste2c_forward_zero_perturbation_and_2hop_dipole_gradient() -> None:
    """STE-2c 前向绝对零扰动且 2 跳孙代偶极根节点获得非零梯度。"""
    torch.manual_seed(2)
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    splitter = HilbertOptimalSplitter(k=64, m_budget=20)
    splitter.train()
    splitter.set_schedule(newton_tau=0.5, noise_scale=0.0)

    scores = torch.randn(1, grid.num_candidates, requires_grad=True)
    x_all = torch.randn(1, grid.num_candidates, 16)
    # 强制构造 d=3 孙代极性偶极信号（其余位置 0）
    x_all[:, : grid.num_internal] = 0.0
    x_all[:, grid.num_internal :] = 1.0
    w_ch = torch.full((1, grid.num_internal, 4), 0.25)
    dec = splitter(scores, grid)

    x_leaves = x_all.gather(1, dec.selected_idx.unsqueeze(-1).expand(-1, -1, 16))
    x_tilde = attach_ste2c_counterfactual(x_all, dec, w_ch, grid)
    assert (x_tilde - x_leaves).abs().max().item() == 0.0

    # 反传应使 d=1 祖先根得分获得非零梯度（2+ 跳望远镜穿透）
    loss = x_tilde.sum()
    loss.backward()
    assert scores.grad is not None
    assert scores.grad[:, :4].abs().sum().item() > 0.0
