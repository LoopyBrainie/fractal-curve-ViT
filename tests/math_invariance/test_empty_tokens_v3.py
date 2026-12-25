"""空分割的输出形状。

文档要求保留 batch，并给出一个 token 槽。V3 这个槽是 CLS，深度哨兵是 -1，
不再额外伪造一个 patch。零张量经过 LayerNorm 后等于仿射 bias。
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from fractal_curve_vit.core.constants import MAX_LEVEL_CAPACITY
from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed


def test_empty_split_keeps_batch_and_cls_slot() -> None:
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
    with torch.no_grad():
        embed.norm.bias.fill_(0.25)
        embed.norm.weight.fill_(1.0)
    images = torch.zeros(3, 3, 16, 16)
    empty = [SimpleNamespace(num_tokens=0, tokens=[]) for _ in range(3)]
    output = embed(images, empty)
    assert output.tokens.shape == (3, 1, 8)
    assert output.levels_info.shape == (3, 1, MAX_LEVEL_CAPACITY + 1)
    assert output.num_patch_tokens == 0
    assert torch.all(output.levels_info[:, 0, 0] == -1)
    torch.testing.assert_close(output.tokens, torch.full((3, 1, 8), 0.25))
