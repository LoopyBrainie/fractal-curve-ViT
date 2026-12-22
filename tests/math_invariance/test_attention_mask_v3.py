"""注意力掩码的数值边界。

指导文档只规定两件事::

    布尔掩码: 被屏蔽位置写成 -1e4，不用 -inf
    浮点掩码: 直接相加

-inf 会让一整行都被屏蔽时 softmax 变成 NaN。-1e4 仍是有限数，softmax 有定义。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fractal_curve_vit.models.manifold_attention import apply_attention_mask


def test_blocked_position_is_finite_sentinel() -> None:
    scores = torch.tensor([[[[0.0, 3.0]]]])
    mask = torch.tensor([[[[True, False]]]])
    got = apply_attention_mask(scores, mask)
    assert got[0, 0, 0, 0] == 0.0
    assert got[0, 0, 0, 1] == -1e4
    assert torch.isfinite(got).all()


def test_all_blocked_row_has_finite_softmax() -> None:
    scores = torch.zeros(1, 1, 1, 3)
    mask = torch.zeros(1, 1, 1, 3, dtype=torch.bool)
    got = apply_attention_mask(scores, mask)
    probs = F.softmax(got, dim=-1)
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(1, 1, 1), atol=1e-6, rtol=0)
    broken = F.softmax(torch.full_like(scores, float("-inf")), dim=-1)
    assert torch.isnan(broken).all()


def test_float_mask_is_added() -> None:
    scores = torch.tensor([[1.0, 2.0]])
    bias = torch.tensor([[0.25, -0.5]])
    got = apply_attention_mask(scores, bias)
    torch.testing.assert_close(got, scores + bias, atol=1e-6, rtol=0)
