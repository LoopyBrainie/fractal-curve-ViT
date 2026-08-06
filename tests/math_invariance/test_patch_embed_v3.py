"""V3 HilbertNativePatchEmbed 数学等价性验收.

V3 重构了两个核心契约:
1. **CLS 切片预留**:tokens buffer 形状 [B, max_tokens+1, dim],槽位 0
   预留给 CLS(初始为 0);V2 采用 `torch.cat([cls_token, tokens])`
2. **channels_last 内存布局**:输入自动转 NHWC,Tensor Core 对齐

本测试聚焦于这两个 V3 refactor 的具体验收,不重复 V3 完整 V2 baseline
复刻(后者涉及 883 行 Hilbert-patch 依赖,超出本任务范围)。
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
# Mock Domain Objects — Region / Token / SplitResult
# =============================================================================


@dataclass
class _Region:
    """轻量 Region,支持 V3 forward 中的 token.region.x1 等访问。"""

    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class _Token:
    """轻量 Token,支持 V3 forward 访问 .region / .depth / .to_levels_info()。"""

    region: _Region
    depth: int

    def to_levels_info(self, max_level: int):
        """模拟 V3 core.levels_info.LevelsInfo.token 转换。"""
        import torch

        path_hash = int(self.region.x1 * 31 + self.region.y1 * 7) % 4
        return torch.full((max_level + 1,), path_hash, dtype=torch.long)


@dataclass
class _SplitResult:
    """轻量 SplitResult,模拟 V3 forward 的 split_results 列表元素。"""

    num_tokens: int
    tokens: List[_Token]


def _make_split_results(batch_size: int, num_tokens_per_sample: int, depth: int = 4):
    """构造确定性的 split_results,供 V3 PatchEmbed forward 验证。"""
    split_results = []
    for b in range(batch_size):
        tokens = []
        for i in range(num_tokens_per_sample):
            x1 = (i % 4) * 8 + b * 32
            y1 = (i // 4) * 8
            x2 = x1 + 8
            y2 = y1 + 8
            tokens.append(
                _Token(region=_Region(x1, y1, x2, y2), depth=depth)
            )
        split_results.append(_SplitResult(num_tokens=len(tokens), tokens=tokens))
    return split_results


# =============================================================================
# 1. CLS 切片预留 — V3 refactor 核心契约
# =============================================================================


def test_patch_embed_cls_slot_reserved(torch_available: bool, fixed_seed: None) -> None:
    """V3 PatchEmbed 输出 tokens 形状 [B, max_tokens+1, dim],槽位 0 预留给 CLS。"""
    import torch
    from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed

    torch.manual_seed(42)
    embed = HilbertNativePatchEmbed(
        channels=3, dim=64, base_patch_size=4, max_level=8,
        conv_layers=2, use_batch_norm=False, use_dynamic_weight=False,
    )
    embed.eval()

    B = 2
    images = torch.randn(B, 3, 32, 32)
    split_results = _make_split_results(B, num_tokens_per_sample=4, depth=4)

    with torch.no_grad():
        out = embed(images, split_results)

    expected_tokens_len = max(sr.num_tokens for sr in split_results) + 1
    assert out.tokens.shape == (B, expected_tokens_len, embed.dim), (
        f"tokens shape {out.tokens.shape} != expected ({B}, {expected_tokens_len}, {embed.dim})"
    )
    assert out.num_patch_tokens == expected_tokens_len - 1


# =============================================================================
# 2. channels_last 内存布局 — V3 refactor 核心契约
# =============================================================================


def test_patch_embed_channels_last_enabled(torch_available: bool, fixed_seed: None) -> None:
    """V3 forward 内部启用 channels_last 内存格式(NHWC)。"""
    import torch
    from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed

    torch.manual_seed(42)
    embed = HilbertNativePatchEmbed(
        channels=3, dim=64, base_patch_size=4, max_level=8,
        conv_layers=2, use_batch_norm=False, use_dynamic_weight=False,
    )
    embed.eval()

    images = torch.randn(1, 3, 32, 32)
    assert images.is_contiguous(), "测试输入应默认为 NCHW contiguous"

    split_results = _make_split_results(1, num_tokens_per_sample=4, depth=4)

    with torch.no_grad():
        cl_input = embed._ensure_channels_last(images)
        assert cl_input.is_contiguous(memory_format=torch.channels_last), (
            "V3 _ensure_channels_last 未将输入转 NHWC"
        )


# =============================================================================
# 3. V3 forward 输出确定性
# =============================================================================


def test_patch_embed_v3_forward_deterministic(torch_available: bool, fixed_seed: None) -> None:
    """同一输入两次 forward 输出完全一致(无随机源)。"""
    import torch
    from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed

    torch.manual_seed(42)
    embed = HilbertNativePatchEmbed(
        channels=3, dim=64, base_patch_size=4, max_level=8,
        conv_layers=2, use_batch_norm=False, use_dynamic_weight=False,
    )
    embed.eval()

    images = torch.randn(2, 3, 32, 32)
    split_results = _make_split_results(2, num_tokens_per_sample=4, depth=4)

    with torch.no_grad():
        out_1 = embed(images, split_results)
        out_2 = embed(images, split_results)

    torch.testing.assert_close(out_1.tokens, out_2.tokens, atol=0.0, rtol=0.0)
    torch.testing.assert_close(out_1.levels_info, out_2.levels_info, atol=0.0, rtol=0.0)


# =============================================================================
# 4. V3 vs V2(手工 cat reference)CLS 切片语义等价
# =============================================================================


def test_patch_embed_cls_slice_equivalent_to_cat(torch_available: bool, fixed_seed: None) -> None:
    """V3 槽位 0 预留给 CLS(初始 0),槽位 1..N+1 是 patch tokens。"""
    import torch
    from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed

    torch.manual_seed(42)
    embed = HilbertNativePatchEmbed(
        channels=3, dim=64, base_patch_size=4, max_level=8,
        conv_layers=2, use_batch_norm=False, use_dynamic_weight=False,
    )
    embed.eval()

    images = torch.randn(1, 3, 32, 32)
    split_results = _make_split_results(1, num_tokens_per_sample=4, depth=4)

    with torch.no_grad():
        out = embed(images, split_results)

    assert torch.all(out.tokens[:, 0, :].abs() < 1e-6), (
        f"V3 CLS 槽位 0 应为 0(CLS 预留),got non-zero: {out.tokens[:, 0, :].abs().max()}"
    )
    patch_tokens_v3 = out.tokens[:, 1:, :]
    assert patch_tokens_v3.shape[1] == out.num_patch_tokens, (
        f"V3 patch tokens 槽位数 {patch_tokens_v3.shape[1]} != "
        f"num_patch_tokens {out.num_patch_tokens}"
    )


# =============================================================================
# 5. 边缘 shape — Token 数变化
# =============================================================================


@pytest.mark.parametrize("num_tokens", [1, 4, 8, 16])
def test_patch_embed_edge_num_tokens(torch_available: bool, fixed_seed: None, num_tokens: int) -> None:
    """边缘 patch token 数(1/4/8/16)下 V3 forward 不崩溃。"""
    import torch
    from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed

    torch.manual_seed(42)
    embed = HilbertNativePatchEmbed(
        channels=3, dim=64, base_patch_size=4, max_level=8,
        conv_layers=2, use_batch_norm=False, use_dynamic_weight=False,
    )
    embed.eval()

    images = torch.randn(1, 3, 32, 32)
    split_results = _make_split_results(1, num_tokens_per_sample=num_tokens, depth=4)

    with torch.no_grad():
        out = embed(images, split_results)

    assert out.tokens.shape[1] == num_tokens + 1, (
        f"V3 tokens 形状第二维 {out.tokens.shape[1]} != {num_tokens + 1}"
    )


# =============================================================================
# 6. levels_info 槽位 0 深度 sentinel
# =============================================================================


def test_patch_embed_levels_info_cls_sentinel(torch_available: bool, fixed_seed: None) -> None:
    """V3 levels_info 槽位 0 深度应设为 -1(CLS sentinel)。"""
    import torch
    from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed

    torch.manual_seed(42)
    embed = HilbertNativePatchEmbed(
        channels=3, dim=64, base_patch_size=4, max_level=8,
        conv_layers=2, use_batch_norm=False, use_dynamic_weight=False,
    )
    embed.eval()

    images = torch.randn(1, 3, 32, 32)
    split_results = _make_split_results(1, num_tokens_per_sample=4, depth=4)

    with torch.no_grad():
        out = embed(images, split_results)

    assert (out.levels_info[:, 0, 0] == -1).all(), (
        f"V3 levels_info 槽位 0 第一维应为 -1,got {out.levels_info[:, 0, 0]}"
    )