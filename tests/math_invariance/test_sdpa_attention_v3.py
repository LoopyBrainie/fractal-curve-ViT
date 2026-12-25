"""注意力主路径使用 SDPA，布尔屏蔽位置填 ``ATTENTION_MASK_FILL``（源自 ``core/constants.py``）。"""

from __future__ import annotations

import inspect

import torch
import torch.nn.functional as F

from fractal_curve_vit.core.constants import ATTENTION_MASK_FILL
from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
from fractal_curve_vit.models.manifold_attention import ManifoldNativeAttention


def _spec(dim: int = 32, heads: int = 1, dim_head: int = 32):
    return derive_static_spec(
        FractalViTConfig(dim=dim, heads=heads, dim_head=dim_head, num_classes=2, depth=1)
    )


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
    module = ManifoldNativeAttention(dim=32, heads=2, dim_head=32, static_spec=_spec(32, 2, 32))
    module.eval()
    x = torch.randn(2, 5, 32)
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
    module = ManifoldNativeAttention(dim=32, heads=1, dim_head=32, static_spec=_spec())
    module.eval()
    x = torch.randn(1, 3, 32)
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
    module = ManifoldNativeAttention(dim=32, heads=1, dim_head=32, static_spec=_spec())
    module.eval()
    x = torch.randn(1, 2, 32)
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
    module = ManifoldNativeAttention(dim=32, heads=1, dim_head=32, static_spec=_spec())
    module.eval()
    x = torch.randn(1, 2, 32)
    mask = torch.zeros(1, 1, 1, 2, dtype=torch.bool)
    with torch.no_grad():
        got = module(x, attention_mask=mask)
    assert torch.isfinite(got).all()
