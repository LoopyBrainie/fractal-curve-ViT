"""QKV 在维度重排后必须连续。"""

from __future__ import annotations

import inspect

import torch

from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
from fractal_curve_vit.models.manifold_attention import ManifoldNativeAttention


def _spec():
    return derive_static_spec(
        FractalViTConfig(dim=32, heads=2, dim_head=32, num_classes=2, depth=1)
    )


def test_permuted_qkv_is_contiguous_before_sdpa() -> None:
    torch.manual_seed(0)
    module = ManifoldNativeAttention(dim=32, heads=2, dim_head=32, static_spec=_spec())
    module.eval()
    x = torch.randn(2, 4, 32)
    seen = {}
    real = torch.nn.functional.scaled_dot_product_attention

    def spy(query, key, value, **kwargs):
        seen["query"] = query
        seen["key"] = key
        seen["value"] = value
        return real(query, key, value, **kwargs)

    torch.nn.functional.scaled_dot_product_attention = spy
    try:
        with torch.no_grad():
            module(x)
    finally:
        torch.nn.functional.scaled_dot_product_attention = real

    for name in ("query", "key", "value"):
        tensor = seen[name]
        assert tensor.is_contiguous(), f"{name} is not contiguous after permute"
        assert tensor.shape == (2, 2, 4, 32)

    source = inspect.getsource(ManifoldNativeAttention.forward)
    assert ".contiguous()" in source


def test_contiguous_layout_does_not_change_values() -> None:
    torch.manual_seed(1)
    module = ManifoldNativeAttention(dim=32, heads=2, dim_head=32, static_spec=_spec())
    module.eval()
    x = torch.randn(2, 4, 32)
    with torch.no_grad():
        got = module(x)
        qkv = module.qkv(x).reshape(2, 4, 3, 2, 32)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).contiguous().unbind(0)
        expected = module.proj(
            torch.nn.functional.scaled_dot_product_attention(
                q, k, v, scale=module.scale
            ).transpose(1, 2).reshape(2, 4, module.inner_dim)
        )
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
