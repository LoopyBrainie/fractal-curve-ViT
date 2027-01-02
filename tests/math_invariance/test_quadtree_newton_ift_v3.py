"""Stage 2 数学不变性门禁：前缀闭合、预算守恒、边界短路、A2 零翻转与 IFT gradcheck。"""

from __future__ import annotations

import torch

from fractal_curve_vit.models.hilbert_splitter import (
    D4SymmetricSmoother2D,
    HilbertOptimalSplitter,
    _SafeguardedNewtonBisectionIFT,
    _soft_min_prefix_envelope,
    _spherical_agg,
    attach_ste2c_counterfactual,
)
from fractal_curve_vit.models.quadtree_candidates import QuadtreeCandidateGrid, RegionScorer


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


def test_newton_sub_ulp_stability_float32() -> None:
    """float32 极端负对数域 ell ~ N(-16, 0.5^2), tau=0.3 无亚 ULP 根弹出。"""
    torch.manual_seed(123)
    l_split = -16.0 + 0.5 * torch.randn(32, 84, dtype=torch.float32)
    active = torch.ones(84, dtype=torch.bool)
    m_eff = torch.tensor(20, dtype=torch.long)
    tau = torch.tensor(0.3, dtype=torch.float32)
    p = _SafeguardedNewtonBisectionIFT.apply(l_split, m_eff, active, tau)
    max_err = (p.sum(dim=-1) - 20.0).abs().max().item()
    assert max_err < 1e-4, f"Sub-ULP Newton budget error={max_err}"


def test_soft_min_prefix_envelope_zero_violations_float32() -> None:
    """10,000 对随机噪声父子在差分 softplus Soft-Min 下零前缀闭合越界。"""
    torch.manual_seed(99)
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    # 10,000 / 80 = 125 个 batch，覆盖全部 80 对内部父子关系（10,000 对）
    v = torch.randn(125, grid.num_internal, dtype=torch.float32) * 3.0
    ell = _soft_min_prefix_envelope(v, grid)
    parents = grid.internal_parent_idx
    valid = parents >= 0
    child_l = ell[:, valid]
    parent_l = ell[:, parents[valid]]
    violations = int((child_l > parent_l).sum().item())
    assert violations == 0, f"Found {violations} Soft-Min prefix violations"

    # 配对 stable argsort 后硬树前缀闭合 0 违规
    splitter = HilbertOptimalSplitter(k=64, m_budget=20)
    splitter.eval()
    raw = torch.randn(16, grid.num_candidates, dtype=torch.float32) * 10.0
    dec = splitter(raw, grid)
    _assert_prefix_closed(dec.is_split, grid)


def test_d4_smoother_nonzero_init_grad_unit_dc_and_replicate() -> None:
    """D4SymmetricSmoother2D: 2 参数初值 -4.0、单位直流、非零初始梯度、2x2 无对角反相。"""
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    smoother = D4SymmetricSmoother2D()
    assert smoother.theta.numel() == 2
    assert torch.allclose(smoother.theta, torch.full((2,), -4.0))

    kernel = smoother._build_kernel(torch.float32, torch.device("cpu"))
    assert abs(kernel.sum().item() - 1.0) < 1e-6

    scores = torch.randn(2, grid.num_internal, requires_grad=True)
    out = smoother(scores, grid)
    (out.square().sum()).backward()
    assert smoother.theta.grad is not None
    assert smoother.theta.grad.abs().min().item() > 0.0

    # 2x2 恒值场直流严格守恒
    ones = torch.ones(1, grid.num_internal)
    out_ones = smoother(ones, grid)
    assert (out_ones - 1.0).abs().max().item() < 1e-6


def test_step0_k64_inhomogeneous_multiscale_mixed_depths_and_low_iou() -> None:
    """步 0 K=64 在空间非均匀多尺度样本上产出混合深度且 Hard Pairwise IoU < 0.90。"""
    from fractal_curve_vit.models.patch_embed import DWStem
    from fractal_curve_vit.models.quadtree_candidates import extract_riemann_pyramid_and_anova

    torch.manual_seed(7)
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    stem = DWStem(3, 64)
    scorer = RegionScorer(dim=64, min_level=1, max_capacity=4)
    splitter = HilbertOptimalSplitter(k=64, m_budget=20)
    splitter.eval()

    # 构造 8 张空间非均匀多尺度图像（不同象限/尺度的强纹理前景块）
    imgs = torch.zeros(8, 3, 64, 64)
    for i in range(8):
        y0 = (i * 7) % 44
        x0 = (i * 11) % 44
        s = 12 + (i % 3) * 4
        yy, xx = torch.meshgrid(torch.arange(s), torch.arange(s), indexing="ij")
        pat = (((yy // 2) + (xx // 2)) % 2).float() * 2.0 - 1.0
        imgs[i, :, y0 : y0 + s, x0 : x0 + s] = pat.unsqueeze(0) * 2.0

    with torch.no_grad():
        feat = stem(imgs)
        _, node_feats, polar_stats, sig_bet = extract_riemann_pyramid_and_anova(feat, 1, 4, 4)
        n_int = grid.num_internal
        normed_int = torch.nn.functional.rms_norm(node_feats[:, :n_int], (64,))
        scores = scorer(
            normed_int,
            grid.depths[:n_int],
            polar_stats[:, :n_int],
            sigma_between=sig_bet,
        )
        dec = splitter(scores, grid)

    depths = dec.leaf_depths
    unique_depths = sorted(set(depths.unique().tolist()))
    assert len(unique_depths) >= 2, f"Expected mixed depths at step 0, got {unique_depths}"

    # 计算成对 Hard Pairwise IoU
    is_split = dec.is_split.float()
    inter = is_split @ is_split.T
    sums = is_split.sum(dim=-1, keepdim=True)
    union = sums + sums.T - inter
    iou_mat = inter / union.clamp(min=1.0)
    iu = torch.triu_indices(8, 8, offset=1)
    mean_iou = iou_mat[iu[0], iu[1]].mean().item()
    assert mean_iou < 0.90, f"Step-0 Hard Pairwise IoU={mean_iou:.4f} >= 0.90"


def test_spherical_agg_zero_drift_and_ste2c_sentinel_safety() -> None:
    """SphericalAgg 恒值 1->4 中性分裂零漂移；零向量得 0；STE-2c d=1 边界无负索引隐患。"""
    # Post-FiLM 半径 r ≈ 1.7
    ch = torch.randn(2, 10, 1, 16)
    ch = ch / ch.square().mean(dim=-1, keepdim=True).sqrt() * 1.7
    ch_rep = ch.expand(2, 10, 4, 16).contiguous()
    w = torch.tensor([0.1, 0.2, 0.3, 0.4]).view(1, 1, 4).expand(2, 10, 4)
    agg = _spherical_agg(ch_rep, w)
    assert (agg - ch.squeeze(2)).abs().max().item() < 1e-5

    # 零向量严格为 0
    zeros = torch.zeros(1, 2, 4, 8)
    assert (_spherical_agg(zeros, torch.full((1, 2, 4), 0.25)) == 0.0).all()

    # 纯 d=1 叶子（m_eff=0, pa=-1 sentinel）安全执行且无梯度窃取
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    splitter = HilbertOptimalSplitter(k=64, m_budget=20)
    splitter.eval()
    scores = torch.randn(2, grid.num_candidates, requires_grad=True)
    dec0 = splitter(scores, grid, m_eff=0)
    x_all = torch.randn(2, grid.num_candidates, 16, requires_grad=True)
    w_ch = torch.full((2, grid.num_internal, 4), 0.25)
    out0 = attach_ste2c_counterfactual(x_all, dec0, w_ch, grid, scale_by_leaf_count=False)
    assert torch.isfinite(out0).all()
    out0.sum().backward()
    assert scores.grad is not None and torch.isfinite(scores.grad).all()
