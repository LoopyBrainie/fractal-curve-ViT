"""weighted 池化（源 _apply_pooling I30-11，公式已确认）。

    w_i = split_prob_i · token_mask_i      # padding (depth<0) 权重为 0
    z   = Σ_i (w_i / Σ_j w_j) · x_i        # 分母 clamp(min=PROB_EPSILON)

均匀 split_probs 时退化为有效 token 的 mean。权重高的 token 贡献大。
缺少 split_probs 时显式拒绝，不静默回退（源 Bug C 的教训）。
"""

from __future__ import annotations

import pytest
import torch

from fractal_curve_vit.core.constants import PROB_EPSILON
from fractal_curve_vit.models.fractal_vit import pool_tokens


def test_uniform_probs_equal_mean_over_valid() -> None:
    tokens = torch.randn(1, 4, 8)
    depths = torch.tensor([[0, 2, 1, -1]])
    probs = torch.ones(1, 4)
    got = pool_tokens(tokens, depths, "weighted", split_probs=probs)
    expected = tokens[0, 1:3].mean(dim=0)
    torch.testing.assert_close(got[0], expected, atol=1e-6, rtol=1e-6)


def test_weights_follow_split_probs() -> None:
    tokens = torch.tensor([[[999.0], [1.0], [3.0], [100.0]]])
    depths = torch.tensor([[0, 1, 1, -1]])  # 槽位 0 是 CLS，第 4 个是 padding
    probs = torch.tensor([[999.0, 3.0, 1.0, 99.0]])
    got = pool_tokens(tokens, depths, "weighted", split_probs=probs)
    # CLS 与 padding 权重归零：z = (3*1 + 1*3)/4 = 1.5
    torch.testing.assert_close(got, torch.tensor([[1.5]]), atol=1e-6, rtol=1e-6)


def test_zero_probs_do_not_divide_by_zero() -> None:
    tokens = torch.randn(1, 3, 4)
    depths = torch.tensor([[0, 1, 1]])
    probs = torch.zeros(1, 3)
    got = pool_tokens(tokens, depths, "weighted", split_probs=probs)
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, torch.zeros(1, 4), atol=1e-6, rtol=0)


def test_weighted_requires_split_probs() -> None:
    tokens = torch.randn(1, 3, 4)
    depths = torch.tensor([[0, 1, 1]])
    with pytest.raises(ValueError, match="split_probs"):
        pool_tokens(tokens, depths, "weighted")


def test_weights_sum_to_one_over_valid() -> None:
    torch.manual_seed(0)
    tokens = torch.randn(2, 5, 4)
    depths = torch.tensor([[0, 1, 2, -1, -1], [0, 1, 1, 1, -1]])
    probs = torch.rand(2, 5)
    got = pool_tokens(tokens, depths, "weighted", split_probs=probs)
    # 手工参照：逐 batch 归一化加权（排除槽位 0 CLS 与 padding）
    for b in range(2):
        valid = depths[b, 1:] >= 0
        w = probs[b, 1:] * valid.float()
        w = w / w.sum().clamp(min=PROB_EPSILON)
        expected = (tokens[b, 1:] * w.unsqueeze(-1)).sum(dim=0)
        torch.testing.assert_close(got[b], expected, atol=1e-6, rtol=1e-6)


def test_model_weighted_pool_end_to_end() -> None:
    from fractal_curve_vit.core.constants import MAX_LEVEL_CAPACITY
    from fractal_curve_vit.core.contract import FractalViTConfig
    from fractal_curve_vit.core.levels_info import LevelsInfo
    from fractal_curve_vit.models.fractal_vit import FractalCurveViT

    torch.manual_seed(0)
    model = FractalCurveViT(
        FractalViTConfig(
            dim=16,
            heads=1,
            dim_head=16,
            num_classes=2,
            depth=0,
            pool="weighted",
            rope_mode="none",
            use_final_norm=False,
        )
    )
    model.eval()
    tokens = torch.randn(1, 4, 16)
    data = torch.zeros(1, 4, MAX_LEVEL_CAPACITY + 1, dtype=torch.long)
    data[0, 1, 0] = 1
    data[0, 2, 1] = 1
    data[0, :, -1] = torch.tensor([0, 2, 1, -1])
    levels = LevelsInfo(data, max_level=MAX_LEVEL_CAPACITY)
    probs = torch.tensor([[999.0, 3.0, 1.0, 99.0]])
    with torch.no_grad():
        stats = model(tokens, levels, split_probs=probs)
    expected = (3.0 * tokens[0, 1] + 1.0 * tokens[0, 2]) / 4.0
    torch.testing.assert_close(stats.features[0], expected, atol=1e-5, rtol=1e-5)
