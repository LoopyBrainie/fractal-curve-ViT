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
