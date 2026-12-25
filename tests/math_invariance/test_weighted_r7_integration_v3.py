"""weighted 池化 + R7-A 调制 + R12 L_skew 的组合训练步。

新迁移组件一起工作：split_probs 加权池化 → 分类头 → clamp → R7-A M；
R12 L_skew 由模型实际 depths 的 P_batch 驱动。梯度有限且流到
alpha_raw 与 split_probs（加权池化可微）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fractal_curve_vit.core.constants import MAX_LEVEL_CAPACITY
from fractal_curve_vit.core.contract import FractalViTConfig
from fractal_curve_vit.core.levels_info import LevelsInfo
from fractal_curve_vit.core.measure_auxiliary_loss import (
    R12AuxLoss,
    batch_depth_distribution,
)
from fractal_curve_vit.models.fractal_vit import FractalCurveViT


def test_weighted_r7_training_step_finite_and_differentiable() -> None:
    torch.manual_seed(0)
    model = FractalCurveViT(
        FractalViTConfig(dim=32, heads=1, dim_head=32, num_classes=3, depth=1, pool="weighted")
    )
    model.train()
    L = MAX_LEVEL_CAPACITY
    tokens = torch.randn(2, 4, 32)
    data = torch.zeros(2, 4, L + 1, dtype=torch.long)
    data[0, 1, 0] = 1
    data[0, :, -1] = torch.tensor([0, 1, 2, -1])
    data[1, 2, 0] = 1
    data[1, 3, 0] = 1
    data[1, :, -1] = torch.tensor([0, 1, 2, 2])
    levels = LevelsInfo(data, max_level=L)
    split_probs = torch.rand(2, 4, requires_grad=True)

    stats = model(tokens, levels, split_probs=split_probs)
    task = F.cross_entropy(stats.logits, torch.tensor([0, 2]))

    r12 = R12AuxLoss()
    p_batch = batch_depth_distribution(levels.depths, max_level=L)
    skew = r12.alpha_skew * r12.compute_l_skew(p_batch)
    loss = task + skew
    loss.backward()

    assert torch.isfinite(loss)
    for param in model.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()
    # 梯度流到 R7-A 的 alpha_raw 与 weighted 的 split_probs
    assert model.alpha_modulator.alpha_raw.grad is not None
    assert split_probs.grad is not None
    assert torch.isfinite(split_probs.grad).all()


def test_r7_modulation_scales_weighted_logits() -> None:
    torch.manual_seed(1)
    model = FractalCurveViT(
        FractalViTConfig(
            dim=16, heads=1, dim_head=16, num_classes=3, depth=0, pool="weighted", rope_mode="none"
        )
    )
    model.eval()
    tokens = torch.randn(1, 3, 16)
    data = torch.zeros(1, 3, MAX_LEVEL_CAPACITY + 1, dtype=torch.long)
    data[0, 1, 0] = 1
    data[0, :, -1] = torch.tensor([0, 1, 2])
    levels = LevelsInfo(data, max_level=MAX_LEVEL_CAPACITY)
    probs = torch.ones(1, 3)
    with torch.no_grad():
        base = model(tokens, levels, split_probs=probs).logits
        model.alpha_modulator.logit_scale = 2.0  # alpha_raw=0 → M=2 均匀
        scaled = model(tokens, levels, split_probs=probs).logits
    torch.testing.assert_close(scaled, base * 2.0, atol=1e-5, rtol=1e-5)
