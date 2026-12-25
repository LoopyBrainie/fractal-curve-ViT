"""SharedConv 的降采样结构。

文档 §1.2.2::

    Conv2d(C, dim/2, kernel=p, stride=p)
    BatchNorm + GELU
    其后每一层 Conv2d(3, padding=1) + BatchNorm + GELU
    输出 [B, dim, H/p, W/p]

最后一层不再接 GELU。默认 ``p = 4``、``conv_layers = 2``。
参照实现按这个结构逐层计算，不调用模块的 ``forward``。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed


def _make_embed(dim: int, conv_layers: int = 2, use_batch_norm: bool = True) -> HilbertNativePatchEmbed:
    cfg = FractalViTConfig(
        channels=3,
        dim=dim,
        heads=1,
        dim_head=dim,
        num_classes=2,
        base_patch_size=4,
        conv_layers=conv_layers,
        use_batch_norm=use_batch_norm,
        rope_mode="none",
    )
    return HilbertNativePatchEmbed(cfg, derive_static_spec(cfg))


def _reference(embed: HilbertNativePatchEmbed, images: torch.Tensor) -> torch.Tensor:
    layers = list(embed.shared_conv)
    value = images
    index = 0
    while index < len(layers):
        conv = layers[index]
        norm = layers[index + 1]
        activation = layers[index + 2]
        value = conv(value)
        value = norm(value)
        value = activation(value)
        index += 3
    return value


def test_default_stem_halves_channels_then_returns_dim() -> None:
    embed = _make_embed(dim=64, conv_layers=2)
    stem, _, _, expand, _, last = embed.shared_conv
    assert isinstance(stem, nn.Conv2d)
    assert stem.in_channels == 3
    assert stem.out_channels == 32
    assert stem.kernel_size == (4, 4)
    assert stem.stride == (4, 4)
    assert isinstance(expand, nn.Conv2d)
    assert expand.kernel_size == (3, 3)
    assert expand.padding == (1, 1)
    assert expand.out_channels == 64
    assert isinstance(last, nn.Identity)


def test_output_shape_and_values_match_documented_stack() -> None:
    torch.manual_seed(0)
    embed = _make_embed(dim=16, conv_layers=2, use_batch_norm=False)
    embed.eval()
    images = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        got = embed.shared_conv(images)
        expected = _reference(embed, images)
    assert got.shape == (2, 16, 8, 8)
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)


def test_single_layer_keeps_dim_and_has_no_extra_activation() -> None:
    embed = _make_embed(dim=16, conv_layers=1)
    stem, _, activation = embed.shared_conv
    assert stem.out_channels == 16
    assert isinstance(activation, nn.Identity)
    images = torch.randn(1, 3, 16, 16)
    with torch.no_grad():
        got = embed.shared_conv(images)
    assert got.shape == (1, 16, 4, 4)
    torch.testing.assert_close(got, embed.shared_conv[1](stem(images)))
