"""TrainingStats 前向契约（ARCHIVE_INDEX §2 / INVARIANTS §1.1）。

训练器读取的字段必须正确填充：

    num_tokens         = 有效（depth >= 0）token 数，CLS 计入
    depth_used         = 有效深度的最大值，padding 不参与
    features           = pool(tokens)（cls 取槽位 0）
    transformer_tokens = hidden[:, 1:]（去掉 CLS）

用 depth=0（无 block）使 hidden = tokens，可逐字段手算。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.constants import MAX_LEVEL_CAPACITY
from fractal_curve_vit.core.contract import FractalViTConfig
from fractal_curve_vit.core.levels_info import LevelsInfo
from fractal_curve_vit.models.fractal_vit import FractalCurveViT, pool_tokens


def test_stats_fields_match_contract() -> None:
    torch.manual_seed(0)
    model = FractalCurveViT(
        FractalViTConfig(
            dim=16,
            heads=1,
            dim_head=16,
            num_classes=2,
            depth=0,
            pool="cls",
            rope_mode="none",
            use_final_norm=False,
        )
    )
    model.eval()
    tokens = torch.randn(1, 3, 16)
    # 末列是深度：CLS=0，有效 token=2，padding=-1。
    data = torch.zeros(1, 3, MAX_LEVEL_CAPACITY + 1, dtype=torch.long)
    data[0, 1, 0] = 1
    data[0, :, -1] = torch.tensor([0, 2, -1])
    levels = LevelsInfo(data, max_level=MAX_LEVEL_CAPACITY)
    with torch.no_grad():
        stats = model(tokens, levels)

    assert torch.equal(stats.num_tokens, torch.tensor([1]))
    assert torch.equal(stats.depth_used, torch.tensor([2]))
    torch.testing.assert_close(stats.features, tokens[:, 0])
    torch.testing.assert_close(stats.transformer_tokens, tokens[:, 1:])
    assert stats.features.shape == (1, 16)
    assert stats.transformer_tokens.shape == (1, 2, 16)


def test_depth_used_ignores_padding() -> None:
    torch.manual_seed(1)
    model = FractalCurveViT(
        FractalViTConfig(dim=16, heads=1, dim_head=16, num_classes=2, depth=0, rope_mode="none")
    )
    model.eval()
    tokens = torch.randn(1, 3, 16)
    # 只有 CLS（depth 0）有效，其余 padding。depth_used 应是 0，不是 -1。
    data = torch.zeros(1, 3, MAX_LEVEL_CAPACITY + 1, dtype=torch.long)
    data[0, :, -1] = torch.tensor([0, -1, -1])
    levels = LevelsInfo(data, max_level=MAX_LEVEL_CAPACITY)
    with torch.no_grad():
        stats = model(tokens, levels)
    assert torch.equal(stats.num_tokens, torch.tensor([0]))
    assert torch.equal(stats.depth_used, torch.tensor([0]))


def test_mean_pool_features_ignore_padding() -> None:
    torch.manual_seed(2)
    model = FractalCurveViT(
        FractalViTConfig(
            dim=16,
            heads=1,
            dim_head=16,
            num_classes=2,
            depth=0,
            pool="mean",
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
    with torch.no_grad():
        stats = model(tokens, levels)
    expected = pool_tokens(tokens, levels.depths, "mean")
    torch.testing.assert_close(stats.features, expected)
    # mean 只平均 depth>=0 的 patch 槽位（排除槽位 0 CLS 与 padding）。
    torch.testing.assert_close(stats.features, (tokens[:, 1] + tokens[:, 2]) / 2)
