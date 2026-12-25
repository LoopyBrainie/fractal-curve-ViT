"""LCA 软偏置。

数学 LCA 的对角线是路径全长。注意力偏置必须把对角线清零，
避免 token 给自己加共同祖先项。布尔屏蔽在相加之后执行，
被屏蔽位置仍是 -1e4，不会被 LCA 加回去。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.models.fractal_path import common_ancestor_depth, lca_attention_bias
from fractal_curve_vit.models.manifold_attention import apply_attention_mask


def test_bias_zeros_diagonal_and_keeps_prefix_length() -> None:
    paths = torch.tensor(
        [
            [1, 1, 0, 2],
            [1, 1, 0, 3],
            [1, 0, 2, 2],
        ]
    )
    bias = lca_attention_bias(paths)
    raw = common_ancestor_depth(paths)
    assert bias.shape == (1, 1, 3, 3)
    assert torch.all(bias[0, 0].diag() == 0)
    assert raw[0, 0] == 4
    assert bias[0, 0, 0, 1] == 3
    assert bias[0, 0, 0, 2] == 1
    assert bias[0, 0, 1, 2] == 1


def test_blocked_position_stays_sentinel_after_lca_add() -> None:
    scores = torch.zeros(1, 1, 2, 2)
    bias = torch.full((1, 1, 2, 2), 5.0)
    mask = torch.tensor([[[[True, False], [False, True]]]])
    added = scores + bias
    got = apply_attention_mask(added, mask)
    assert got[0, 0, 0, 1] == -1e4
    assert got[0, 0, 0, 0] == 5.0


def test_enabled_bias_changes_logits_and_is_off_by_default() -> None:
    from fractal_curve_vit.core.constants import MAX_LEVEL_CAPACITY
    from fractal_curve_vit.core.contract import FractalViTConfig
    from fractal_curve_vit.core.levels_info import LevelsInfo
    from fractal_curve_vit.models.fractal_vit import FractalCurveViT

    torch.manual_seed(0)
    off = FractalCurveViT(
        FractalViTConfig(dim=32, heads=1, dim_head=32, num_classes=3, depth=1)
    )
    on = FractalCurveViT(
        FractalViTConfig(
            dim=32, heads=1, dim_head=32, num_classes=3, depth=1, use_lca_bias=True
        )
    )
    on.load_state_dict(off.state_dict())
    off.eval()
    on.eval()
    data = torch.zeros(1, 3, MAX_LEVEL_CAPACITY + 1, dtype=torch.long)
    data[0, 1, 0] = 1
    data[0, 1, -1] = 2
    data[0, 2, 0] = 1
    data[0, 2, 1] = 1
    data[0, 2, -1] = 2
    levels = LevelsInfo(data, max_level=MAX_LEVEL_CAPACITY)
    tokens = torch.randn(1, 3, 32)
    left = off(tokens, levels)
    right = on(tokens, levels)
    assert off.use_lca_bias is False
    assert not torch.allclose(left.transformer_tokens, right.transformer_tokens, atol=1e-5, rtol=1e-5)
