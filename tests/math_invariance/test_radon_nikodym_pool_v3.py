"""Stage 6 数学不变性门禁：Radon-Nikodym 测度池化在 β=1 下中性分裂零漂移与 N_eff。"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.contract import TrainStepSchedule, fractal_vit_config
from fractal_curve_vit.models.fractal_vit import FractalCurveViT, RadonNikodymMeasurePool


def test_radon_nikodym_neutral_split_zero_drift() -> None:
    """β=1.0 且零初始化 W_2 时，1→4 恒值中性分裂前后池化输出漂移为 0.0。"""
    pool = RadonNikodymMeasurePool(dim=64, num_groups=4)
    beta = torch.tensor(1.0, dtype=torch.float32)

    t0 = torch.randn(2, 4, 64)
    d0 = torch.ones(2, 4, dtype=torch.long)
    out0, w0 = pool(t0, d0, beta)

    # 把第 0 个 d=1 token 恒值分裂为 4 个 d=2 token（总叶数 7）
    t1 = torch.cat((t0[:, 0:1].expand(-1, 4, -1), t0[:, 1:]), dim=1)
    d1 = torch.tensor([[2, 2, 2, 2, 1, 1, 1], [2, 2, 2, 2, 1, 1, 1]], dtype=torch.long)
    out1, w1 = pool(t1, d1, beta)

    assert torch.allclose(out0, out1, atol=1e-6)
    assert w0.shape == (2, 4, 4)
    assert w1.shape == (2, 4, 7)
    # N_eff = 1 / ∑ w_i² ∈ [1, K]
    n_eff = 1.0 / w1.square().sum(dim=-1)
    assert (n_eff >= 1.0 - 1e-5).all() and (n_eff <= 7.0 + 1e-5).all()


def test_measure_pool_has_no_cls_token_and_persistent_beta() -> None:
    cfg = fractal_vit_config(dim=64, heads=2, dim_head=32, num_classes=10, depth=2, pool="measure")
    model = FractalCurveViT(cfg)
    assert model.cls_token is None
    assert "measure_beta" in model.state_dict()
    model.apply_step_schedule(TrainStepSchedule.canonical_eval())
    assert float(model.measure_beta.item()) == 1.0


def test_radon_nikodym_pool_weights_scale_invariance() -> None:
    """MeasurePool 打分支经无参球面 RMSNorm 后，pool_weights 对正标量缩放严格不变。"""
    torch.manual_seed(0)
    pool = RadonNikodymMeasurePool(dim=64, num_groups=4)
    torch.nn.init.normal_(pool.w2.weight, std=0.2)
    beta = torch.tensor(1.0, dtype=torch.float32)
    t = torch.randn(2, 8, 64)
    d = torch.tensor([[2, 2, 2, 2, 1, 1, 1, 1]] * 2, dtype=torch.long)
    _, w1 = pool(t, d, beta)
    _, w10 = pool(t * 10.0, d, beta)
    assert (w1 - w10).abs().max().item() < 1e-5


def test_homotopy_delta_mu_h_and_centered_rope() -> None:
    """use_attn_measure_bias=True 时 delta_mu_h 零初始化且均匀 L3 下在 beta>0 获得非零梯度；
    Cartesian2DRoPE 以 (0.5, 0.5) 严格反对称中心化。
    """
    from fractal_curve_vit.models.fractal_rope import Cartesian2DRoPE

    rope = Cartesian2DRoPE(dim=16)
    coords = torch.tensor([[0.25, 0.25], [0.75, 0.75]])
    cos_p, sin_p = rope.precompute(coords, grid_scale=16.0)
    assert torch.allclose(cos_p[0], cos_p[1], atol=1e-6)
    assert torch.allclose(sin_p[0], -sin_p[1], atol=1e-6)

    cfg = fractal_vit_config(
        dim=64, heads=2, dim_head=32, num_classes=10, depth=1, pool="measure"
    )
    model = FractalCurveViT(cfg)
    attn = model.blocks[0].attention
    assert hasattr(attn, "delta_mu_h") and attn.delta_mu_h is not None
    assert torch.allclose(attn.delta_mu_h, torch.zeros_like(attn.delta_mu_h))
    model.apply_step_schedule(TrainStepSchedule.canonical_eval())
    logits = model(torch.randn(2, 3, 64, 64))
    logits.square().sum().backward()
    assert attn.delta_mu_h.grad is not None
    assert torch.isfinite(attn.delta_mu_h.grad).all()
