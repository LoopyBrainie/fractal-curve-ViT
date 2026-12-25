"""Tensor Core MLP 宽度。

    raw = int(dim * 8 / 3)
    hidden = align_up(raw, 64)

文档例子：256 → 704，512 → 1408，768 → 2048。
未给出 mlp_dim 时，分类头使用这个宽度。
"""

from __future__ import annotations

from fractal_curve_vit.core.contract import FractalViTConfig
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.models.swiglu import tensor_core_mlp_dim


def test_documented_widths() -> None:
    assert tensor_core_mlp_dim(256) == 704
    assert tensor_core_mlp_dim(512) == 1408
    assert tensor_core_mlp_dim(768) == 2048


def test_default_head_uses_ratio() -> None:
    model = FractalCurveViT(
        FractalViTConfig(dim=256, heads=4, dim_head=64, num_classes=10, depth=1)
    )
    assert model.blocks[0].ff.swiglu.hidden_dim == 704
