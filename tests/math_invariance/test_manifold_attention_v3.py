"""ManifoldNativeAttention 的文档数据流。"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from fractal_curve_vit.core.constants import MAX_LEVEL_CAPACITY
from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
from fractal_curve_vit.models.fractal_path import coords_from_paths
from fractal_curve_vit.models.manifold_attention import (
    ManifoldNativeAttention,
    apply_attention_mask,
)


def _spec(dim: int = 32, heads: int = 1, dim_head: int = 32):
    return derive_static_spec(
        FractalViTConfig(dim=dim, heads=heads, dim_head=dim_head, num_classes=2, depth=1)
    )


class _Levels:
    def __init__(self, paths: torch.Tensor, depths: torch.Tensor) -> None:
        self.paths = paths
        self.depths = depths


def _plain_attention(
    module: ManifoldNativeAttention, x: torch.Tensor, mask: torch.Tensor | None
) -> torch.Tensor:
    batch, length, _ = x.shape
    qkv = module.qkv(x).reshape(batch, length, 3, module.heads, module.dim_head)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    scores = (q @ k.transpose(-2, -1)) * (module.dim_head ** -0.5)
    if mask is not None:
        scores = apply_attention_mask(scores, mask)
    out = F.softmax(scores, dim=-1) @ v
    return module.proj(out.transpose(1, 2).reshape(batch, length, module.inner_dim))


def test_depth_zero_rope_is_identity() -> None:
    torch.manual_seed(0)
    module = ManifoldNativeAttention(dim=32, heads=1, dim_head=32, static_spec=_spec())
    module.eval()
    levels = _Levels(
        torch.zeros(2, 3, MAX_LEVEL_CAPACITY, dtype=torch.long),
        torch.zeros(2, 3, dtype=torch.long),
    )
    x = torch.randn(2, 3, 32)
    with torch.no_grad():
        got = module(x, levels)
        plain = _plain_attention(module, x, None)
    torch.testing.assert_close(got, plain, atol=1e-5, rtol=1e-5)


def test_split_scale_and_mask_match_documented_flow() -> None:
    torch.manual_seed(1)
    module = ManifoldNativeAttention(dim=32, heads=1, dim_head=32, static_spec=_spec())
    module.eval()
    with torch.no_grad():
        module.rope_fractal.delta_theta.zero_()
    x = torch.randn(1, 2, 32)
    paths = torch.zeros(1, 2, MAX_LEVEL_CAPACITY, dtype=torch.long)
    paths[0, 0, :2] = torch.tensor([1, 0])
    paths[0, 1, :2] = torch.tensor([0, 3])
    depths = torch.tensor([[2, 1]])
    levels = _Levels(paths, depths)
    mask = torch.tensor([[[[True, False]]]])
    with torch.no_grad():
        got = module(x, levels, attention_mask=mask)
        batch, length, _ = x.shape
        qkv = module.qkv(x).reshape(batch, length, 3, module.heads, module.dim_head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        phys = module.phys_dim
        coords = coords_from_paths(paths, depths, module.level_capacity, center=True)
        cos_t, sin_t = module.rope_cartesian(
            coords, depths=depths, grid_scale=module.rope_grid_scale
        )
        q_phys, k_phys = module.rope_cartesian.apply_rotation(
            q[..., :phys], k[..., :phys], cos_t, sin_t
        )
        q_topo = module.rope_fractal(q[..., phys:], levels)
        k_topo = module.rope_fractal(k[..., phys:], levels)
        q = torch.cat((q_phys, q_topo), dim=-1)
        k = torch.cat((k_phys, k_topo), dim=-1)
        scores = apply_attention_mask((q @ k.transpose(-2, -1)) * module.scale, mask)
        expected = module.proj(
            (F.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(batch, length, -1)
        )
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    assert module.scale == module.dim_head ** -0.5
    assert phys == 8
    assert module.rope_grid_scale == 64.0
    assert torch.isfinite(got).all()


def test_all_blocked_row_stays_finite() -> None:
    module = ManifoldNativeAttention(dim=32, heads=1, dim_head=32, static_spec=_spec())
    module.eval()
    x = torch.randn(1, 2, 32)
    mask = torch.zeros(1, 1, 1, 2, dtype=torch.bool)
    with torch.no_grad():
        got = module(x, attention_mask=mask)
    assert torch.isfinite(got).all()


def test_float_bias_changes_output() -> None:
    torch.manual_seed(2)
    module = ManifoldNativeAttention(dim=32, heads=1, dim_head=32, static_spec=_spec())
    module.eval()
    x = torch.randn(1, 2, 32)
    bias = torch.tensor([[[[0.0, 5.0], [-5.0, 0.0]]]])
    with torch.no_grad():
        plain = module(x)
        biased = module(x, attention_mask=bias)
    assert not torch.allclose(plain, biased, atol=1e-5)


def test_rejects_incompatible_head_dim() -> None:
    with pytest.raises(ValueError):
        FractalViTConfig(dim=8, heads=1, dim_head=8, num_classes=2, depth=1)


def test_no_host_sync_in_attention() -> None:
    source = (
        Path(__file__).resolve().parents[2]
        / "src/fractal_curve_vit/models/manifold_attention.py"
    ).read_text(encoding="utf-8")
    assert ".item()" not in source
    assert "torch._dynamo.disable" not in source
