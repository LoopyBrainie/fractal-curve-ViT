"""C1：深度必须落在 ``[-1, max_level]``。

``-1`` 是 padding。更小的深度不能原样进入 levels_info。
大于 ``max_level`` 的深度钳到上界。
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from fractal_curve_vit.core.constants import MAX_LEVEL_CAPACITY
from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed


class _Token:
    def __init__(self, depth: int) -> None:
        self.depth = depth
        self.region = SimpleNamespace(x1=0, y1=0, x2=1, y2=1)


def test_depth_is_clamped_to_documented_range() -> None:
    cfg = FractalViTConfig(
        channels=3,
        dim=8,
        heads=1,
        dim_head=8,
        num_classes=2,
        base_patch_size=4,
        conv_layers=1,
        use_batch_norm=False,
        rope_mode="none",
    )
    embed = HilbertNativePatchEmbed(cfg, derive_static_spec(cfg))
    images = torch.zeros(1, 3, 8, 8)
    splits = [SimpleNamespace(num_tokens=2, tokens=[_Token(-3), _Token(99)])]
    output = embed(images, splits)
    assert torch.equal(output.levels_info[0, 1:, -1], torch.tensor([-1, MAX_LEVEL_CAPACITY]))
