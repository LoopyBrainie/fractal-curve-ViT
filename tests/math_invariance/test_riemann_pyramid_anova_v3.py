"""Stage 1 数学不变性门禁：精确黎曼投影、正交 ANOVA、零悬崖偏移与 32 态 FractalFrameFiLM。"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.constants import D4_GEOM_TABLE, D4_NEXT_TABLE
from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
from fractal_curve_vit.core.curve_hilbert import HilbertCurve
from fractal_curve_vit.models.patch_embed import FractalFrameFiLM, HilbertNativePatchEmbed
from fractal_curve_vit.models.quadtree_candidates import (
    QuadtreeCandidateGrid,
    RegionScorer,
    build_riemann_projection_1d,
    extract_riemann_pyramid_and_anova,
)


def test_riemann_projection_constant_conservation_fp64() -> None:
    """全分辨率 (16/56/96) 常数场 1D 精确黎曼投影误差 <= 1e-15。"""
    for in_size in (16, 32, 56, 96):
        p = build_riemann_projection_1d(16, in_size, dtype=torch.float64)
        row_err = (p.sum(dim=1) - 1.0).abs().max().item()
        assert row_err <= 1e-15, f"in_size={in_size}: row_err={row_err}"
        assert (p >= 0.0).all()


def test_d4_lut_matches_curve_hilbert_l1_to_l6() -> None:
    """8×4 D4 状态机在 L=1..6 下与 curve_hilbert.py 误差 0/4096（q=(y<<1)|x -> h_q）。"""
    mismatches = 0
    for level in range(1, 7):
        n = 1 << level
        xs, ys = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="xy")
        x_f, y_f = xs.reshape(-1), ys.reshape(-1)
        d_ref = HilbertCurve.xy_to_d_batch(n, x_f, y_f)
        d_out = torch.zeros_like(d_ref)
        state = torch.zeros_like(d_ref)
        for k in range(level - 1, -1, -1):
            qx = (x_f >> k) & 1
            qy = (y_f >> k) & 1
            std_q = qx + (qy << 1)
            h_q = D4_GEOM_TABLE[state, std_q]
            d_out = (d_out << 2) | h_q
            state = D4_NEXT_TABLE[state, std_q]
        mismatches += int((d_out != d_ref).sum().item())
    assert mismatches == 0, f"D4 LUT mismatches={mismatches}"


def test_anova_zero_cliff_64_vs_224_and_constant_field() -> None:
    """恒值场方差为 0；64×64 (H'=16, active_max_t=4) 下 d=3 的 g_wit 严格掩码置 0。"""
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    const_feat = torch.full((2, 16, 56, 56), 3.0)
    _, _, stats_const, sig_bet = extract_riemann_pyramid_and_anova(const_feat, 1, 4, 4)
    assert stats_const[..., 1].abs().max().item() <= 2e-5
    assert stats_const[..., 2].abs().max().item() <= 2e-5
    assert sig_bet.abs().max().item() <= 2e-4

    feat_64 = torch.randn(2, 16, 16, 16)
    _, _, stats_64, _ = extract_riemann_pyramid_and_anova(feat_64, 1, 4, 4)
    d3_mask = grid.depths == 3
    assert (stats_64[:, d3_mask, 2] == 0.0).all()


def test_region_scorer_param_budget_a6() -> None:
    """RegionScorer 严格满足 A6 (< 10K，D=384 时 < 6.5K)。"""
    scorer_384 = RegionScorer(dim=384, min_level=1, max_capacity=4)
    total = sum(p.numel() for p in scorer_384.parameters())
    assert total < 6500, f"RegionScorer(D=384) params={total} >= 6500"
    scorer_192 = RegionScorer(dim=192, min_level=1, max_capacity=4)
    assert sum(p.numel() for p in scorer_192.parameters()) < 10000


def test_fractal_frame_film_identity_and_v4_reachability() -> None:
    """零初始化 FractalFrameFiLM 为恒等映射；单根 2 幂恰触达 15/32 行。"""
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    film = FractalFrameFiLM(dim=32, mode="fractal_frame", num_depths=4)
    x = torch.randn(2, grid.num_candidates, 32, requires_grad=True)
    y = film(x, grid.depths, grid.d4_post_states)
    assert torch.allclose(y, x, atol=1e-6)

    loss = y.square().sum()
    loss.backward()
    assert film.film_delta_gamma is not None and film.film_beta is not None
    assert film.film_delta_gamma.weight.grad is not None
    assert film.film_beta.weight.grad is not None

    row_active = film.film_beta.weight.grad.abs().sum(dim=-1) > 0
    assert int(row_active.sum().item()) == 15
    assert int((~row_active).sum().item()) == 17


def test_patch_embed_forward_shapes_no_bn() -> None:
    cfg = FractalViTConfig(dim=64, heads=2, dim_head=32, num_classes=10, depth=2, use_divisive_rms=True)
    spec = derive_static_spec(cfg)
    pe = HilbertNativePatchEmbed(cfg, spec)
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    for name, mod in pe.named_modules():
        assert not isinstance(mod, (torch.nn.BatchNorm2d, torch.nn.GroupNorm)), f"Found BN/GN: {name}"
    x_all, polar_stats, sig_bet = pe(torch.randn(2, 3, 64, 64), grid, 4)
    assert x_all.shape == (2, 340, 64)
    assert polar_stats.shape == (2, 340, 3)
    assert sig_bet.shape == (2, 84)


def test_anova_dc_shift_invariance_and_224_subpatch_g_wit() -> None:
    """Centered ANOVA: +50.0 DC 平移下 polar_stats[..., 1:] 严格不变 (< 1e-5)；
    56×56 亚块高频棋盘下 d=3 的 g_wit > 0。
    """
    torch.manual_seed(42)
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    feat = torch.randn(2, 16, 16, 16, dtype=torch.float32)
    _, _, stats_0, sig_bet_0 = extract_riemann_pyramid_and_anova(feat, 1, 4, 4)
    _, _, stats_shift, sig_bet_shift = extract_riemann_pyramid_and_anova(
        feat + 50.0, 1, 4, 4
    )
    assert (stats_0[..., 1:] - stats_shift[..., 1:]).abs().max().item() < 1e-5
    assert (sig_bet_0 - sig_bet_shift).abs().max().item() < 1e-4

    # 224×224 Stem 输出 56×56（每 16×16 网格含 >1 像素高频交替棋盘）
    yy, xx = torch.meshgrid(
        torch.arange(56, dtype=torch.float32),
        torch.arange(56, dtype=torch.float32),
        indexing="ij",
    )
    checker = ((yy.long() + xx.long()) % 2).float() * 2.0 - 1.0
    feat_56 = checker.view(1, 1, 56, 56).expand(2, 16, 56, 56).contiguous()
    _, _, stats_56, _ = extract_riemann_pyramid_and_anova(feat_56, 1, 4, 5)
    d3_mask = grid.depths == 3
    assert (stats_56[:, d3_mask, 2] > 0.0).all()
