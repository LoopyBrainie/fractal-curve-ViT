"""注意力主路径使用 SDPA，数学仍是文档里的缩放点积。

文档 §1.5 的分数是 ``(q k^T) / sqrt(d_head)``，布尔屏蔽位置填 ``-1e4``。
§4.2.1 和 P0 要求这个乘积由 ``scaled_dot_product_attention`` 计算，
不再显式保存 ``[B, H, N, N]``。

参照实现自己做矩阵乘和 softmax，不调用被测模块的内部辅助函数。
"""

from __future__ import annotations

import inspect

import torch
import torch.nn.functional as F

from fractal_curve_vit.models.manifold_attention import (
    ATTENTION_MASK_FILL,
    ManifoldNativeAttention,
)


class _Levels:
    def __init__(self, paths: torch.Tensor, depths: torch.Tensor) -> None:
        self.paths = paths
        self.depths = depths


def _manual_sdpa(
    module: ManifoldNativeAttention,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    additive_mask: torch.Tensor | None,
) -> torch.Tensor:
    scores = (query @ key.transpose(-2, -1)) * (module.dim_head ** -0.5)
    if additive_mask is not None:
        scores = scores + additive_mask
    return F.softmax(scores, dim=-1) @ value


def _projected(module: ManifoldNativeAttention, x: torch.Tensor):
    batch, length, _ = x.shape
    qkv = module.qkv(x).reshape(batch, length, 3, module.heads, module.dim_head)
    return qkv.permute(2, 0, 3, 1, 4).unbind(0)


def test_sdpa_matches_scaled_dot_product_without_materializing_scores() -> None:
    torch.manual_seed(0)
    module = ManifoldNativeAttention(dim=16, heads=2, dim_head=16, max_level=2)
    module.eval()
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        got = module(x)
        query, key, value = _projected(module, x)
        expected = module.proj(
            _manual_sdpa(module, query, key, value, None)
            .transpose(1, 2)
            .reshape(2, 5, module.inner_dim)
        )
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    source = inspect.getsource(ManifoldNativeAttention.forward)
    assert "scaled_dot_product_attention" in source
    assert "softmax" not in source
    assert "transpose(-2, -1)" not in source


def test_bool_mask_reaches_sdpa_as_documented_fill() -> None:
    torch.manual_seed(1)
    module = ManifoldNativeAttention(dim=16, heads=1, dim_head=16, max_level=2)
    module.eval()
    x = torch.randn(1, 3, 16)
    mask = torch.tensor([[[[True, False, True]]]])
    fill = torch.zeros(1, 1, 1, 3)
    fill = fill.masked_fill(~mask, ATTENTION_MASK_FILL)
    with torch.no_grad():
        got = module(x, attention_mask=mask)
        query, key, value = _projected(module, x)
        expected = module.proj(
            _manual_sdpa(module, query, key, value, fill)
            .transpose(1, 2)
            .reshape(1, 3, module.inner_dim)
        )
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    assert ATTENTION_MASK_FILL == -1e4


def test_float_bias_and_bool_mask_compose_before_sdpa() -> None:
    torch.manual_seed(2)
    module = ManifoldNativeAttention(dim=16, heads=1, dim_head=16, max_level=2)
    module.eval()
    x = torch.randn(1, 2, 16)
    bias = torch.tensor([[[[0.0, 4.0], [-3.0, 0.0]]]])
    mask = torch.tensor([[[[True, False]]]])
    fill = torch.zeros(1, 1, 1, 2).masked_fill(~mask, ATTENTION_MASK_FILL)
    with torch.no_grad():
        got = module(x, attention_mask=mask, lca_bias=bias)
        query, key, value = _projected(module, x)
        expected = module.proj(
            _manual_sdpa(module, query, key, value, bias + fill)
            .transpose(1, 2)
            .reshape(1, 2, module.inner_dim)
        )
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_all_blocked_row_stays_finite_under_sdpa() -> None:
    module = ManifoldNativeAttention(dim=16, heads=1, dim_head=16, max_level=2)
    module.eval()
    x = torch.randn(1, 2, 16)
    mask = torch.zeros(1, 1, 1, 2, dtype=torch.bool)
    with torch.no_grad():
        got = module(x, attention_mask=mask)
    assert torch.isfinite(got).all()
