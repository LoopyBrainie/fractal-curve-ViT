"""边缘 Shape 压力测试 — 综合 cross-module RoPE + PatchEmbed 矩阵.

动态形状:
- N = 128, 256, 1024(对 RoPE)
- B = 1, 2, 8 batch size(RoPE + PatchEmbed)
- num_tokens = 1, 4, 8, 16(对 PatchEmbed)
- max_level = 5, 8, 12(对 RoPE,扩展到非默认值)
- dim 边界 = 64, 192, 256

验收目标
--------
1. **不崩溃**:所有 shape 组合下 forward 返回张量且 shape 正确
2. **数值等价**:V3 RoPE vs V2 baseline(已修正)atol ≤ 1e-5
3. **梯度稳健**:非极端 shape 下反向传播正常
4. **排除 NaN/Inf**:输出张量不应包含 NaN/Inf
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))


# =============================================================================
# 边缘 shape 矩阵 — V3 RoPE vs V2 baseline
# =============================================================================


@pytest.mark.parametrize(
    "B,N,L,D",
    [
        (1, 64, 8, 64),       # 最小 batch
        (2, 128, 8, 64),      # 标准尺寸
        (4, 256, 8, 64),      # 中等
        (8, 1024, 8, 64),     # 大 batch + 大 N
        (1, 1024, 8, 64),     # 单 batch + 大 N
        (16, 64, 8, 64),      # 大 batch
        (2, 64, 5, 40),       # max_level = 5
        (2, 64, 12, 144),     # max_level = 12
        (2, 64, 8, 192),      # dim = 192
        (2, 64, 8, 256),      # dim = 256
    ],
)
def test_rope_v3_vs_v2_edge_shape_matrix(
    B: int, N: int, L: int, D: int,
    torch_available: bool, fixed_seed: None,
) -> None:
    """V3 RoPE 在 10 种 (B, N, L, D) 组合下与 V2 baseline 数值等价。"""
    import torch

    from tests.math_invariance._v2_baseline.fractal_rope_v2 import (
        DirectionAwareSubspacedRoPE_V2,
    )
    from fractal_curve_vit.models.fractal_rope import DirectionAwareSubspacedRoPE

    torch.manual_seed(42)
    v2 = DirectionAwareSubspacedRoPE_V2(dim=D, max_level=L)
    torch.manual_seed(42)
    v3 = DirectionAwareSubspacedRoPE(dim=D, level_capacity=L)
    v2.delta_theta.data.fill_(1e-4)
    v3.delta_theta.data.fill_(1e-4)

    torch.manual_seed(42)
    x = torch.randn(B, 4, N, D)
    paths = torch.randint(0, 4, (B, N, L), dtype=torch.long)
    depths = torch.randint(1, L + 1, (B, N), dtype=torch.long)

    class _LI:
        def __init__(self, p, d):
            self.paths = p
            self.depths = d

    li = _LI(paths, depths)
    v2.eval(); v3.eval()

    with torch.no_grad():
        out_v2 = v2(x, li)
        out_v3 = v3(x, li)

    # NaN/Inf 检测
    assert not torch.isnan(out_v3).any(), f"V3 含 NaN at shape ({B},{N},{L},{D})"
    assert not torch.isinf(out_v3).any(), f"V3 含 Inf at shape ({B},{N},{L},{D})"

    # 数值等价
    torch.testing.assert_close(
        out_v3, out_v2, atol=1e-5, rtol=1e-5,
        msg=f"V3 vs V2 在 shape ({B},{N},{L},{D}) 不一致",
    )


# =============================================================================
# 边缘 shape — V3 PatchEmbed 不崩溃
# =============================================================================


@dataclass
class _Region:
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class _Token:
    region: _Region
    depth: int

    def to_levels_info(self, max_level: int):
        import torch
        path_hash = int(self.region.x1 * 31 + self.region.y1 * 7) % 4
        return torch.full((max_level + 1,), path_hash, dtype=torch.long)


@dataclass
class _SplitResult:
    num_tokens: int
    tokens: List[_Token]


def _make_split_results(batch_size: int, num_tokens_per_sample: int, depth: int = 4):
    split_results = []
    for b in range(batch_size):
        tokens = []
        for i in range(num_tokens_per_sample):
            x1 = (i % 4) * 8 + b * 32
            y1 = (i // 4) * 8
            x2 = x1 + 8
            y2 = y1 + 8
            tokens.append(_Token(region=_Region(x1, y1, x2, y2), depth=depth))
        split_results.append(_SplitResult(num_tokens=len(tokens), tokens=tokens))
    return split_results


@pytest.mark.parametrize(
    "B,num_tokens",
    [
        (1, 1),     # 极小
        (1, 4),     # 标准
        (1, 8),
        (1, 16),
        (2, 4),     # 标准 batch
        (4, 8),     # 中 batch
        (8, 4),     # 大 batch
    ],
)
def test_patch_embed_v3_edge_shape_matrix(
    B: int, num_tokens: int, torch_available: bool, fixed_seed: None,
) -> None:
    """V3 PatchEmbed 在 7 种 (B, num_tokens) 组合下 forward 不崩溃且 shape 正确。"""
    import torch
    from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
    from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed

    torch.manual_seed(42)
    cfg = FractalViTConfig(
        channels=3, dim=64, base_patch_size=4, heads=1, dim_head=64, num_classes=2,
        conv_layers=2, use_batch_norm=False, use_dynamic_weight=False,
        rope_mode="none",
    )
    embed = HilbertNativePatchEmbed(cfg, derive_static_spec(cfg))
    embed.eval()

    images = torch.randn(B, 3, 32, 32)
    split_results = _make_split_results(B, num_tokens_per_sample=num_tokens, depth=4)

    with torch.no_grad():
        out = embed(images, split_results)

    # NaN/Inf 检测
    assert not torch.isnan(out.tokens).any(), f"V3 含 NaN at (B={B}, n={num_tokens})"
    assert not torch.isinf(out.tokens).any(), f"V3 含 Inf at (B={B}, n={num_tokens})"

    # Shape 校验
    assert out.tokens.shape == (B, num_tokens + 1, 64), (
        f"V3 tokens shape {out.tokens.shape} != expected ({B}, {num_tokens + 1}, 64)"
    )


# =============================================================================
# Forward 梯度稳健 — RoPE 在非极端 shape 下反向传播正常
# =============================================================================


@pytest.mark.parametrize("N", [128, 256, 1024])
def test_rope_v3_gradient_robustness_edge_n(
    N: int, torch_available: bool, fixed_seed: None,
) -> None:
    """V3 RoPE 在 N=128/256/1024 下反向传播 grad 无 NaN/Inf。"""
    import torch
    from fractal_curve_vit.models.fractal_rope import DirectionAwareSubspacedRoPE

    torch.manual_seed(42)
    v3 = DirectionAwareSubspacedRoPE(dim=64, level_capacity=8)
    v3.train()

    x = torch.randn(2, 4, N, 64, requires_grad=True)
    paths = torch.randint(0, 4, (2, N, 8), dtype=torch.long)
    depths = torch.randint(1, 9, (2, N), dtype=torch.long)

    class _LI:
        paths = None
        depths = None

    li = _LI()
    li.paths = paths
    li.depths = depths

    out = v3(x, li)
    out.sum().backward()

    assert x.grad is not None, "V3 RoPE 反向传播未生成 grad"
    assert not torch.isnan(x.grad).any(), f"V3 grad 含 NaN at N={N}"
    assert not torch.isinf(x.grad).any(), f"V3 grad 含 Inf at N={N}"
    assert x.grad.abs().max() < 100, f"V3 grad 极值可能爆炸 at N={N}: max={x.grad.abs().max()}"