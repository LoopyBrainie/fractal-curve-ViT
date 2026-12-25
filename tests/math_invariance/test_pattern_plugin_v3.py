"""可选模式插件使用 Hilbert 索引的稳定排序，而不是光栅顺序。

    order = argsort(H(path, depth))
    output = Encoder(tokens, order)

默认关闭。打开时，插件看到的置换必须等于这个排序。
"""

from __future__ import annotations

import torch
from torch import nn

from fractal_curve_vit.core.constants import MAX_LEVEL_CAPACITY
from fractal_curve_vit.core.contract import FractalViTConfig
from fractal_curve_vit.core.levels_info import LevelsInfo, hilbert_index
from fractal_curve_vit.models.fractal_vit import FractalCurveViT


class _Recorder(nn.Module):
    def forward(self, tokens: torch.Tensor, hilbert_order: torch.Tensor) -> torch.Tensor:
        self.last_order = hilbert_order.detach().clone()
        return torch.zeros_like(tokens)


def test_plugin_receives_stable_hilbert_order() -> None:
    model = FractalCurveViT(
        FractalViTConfig(
            dim=16,
            heads=1,
            dim_head=16,
            num_classes=2,
            depth=0,
            rope_mode="none",
            use_pattern_plugin=True,
            use_final_norm=False,
        )
    )
    model.pattern_encoder = _Recorder()
    data = torch.zeros(1, 3, MAX_LEVEL_CAPACITY + 1, dtype=torch.long)
    data[0, 1, 0] = 1
    data[0, 1, -1] = 1
    data[0, 2, -1] = 1
    levels = LevelsInfo(data, max_level=MAX_LEVEL_CAPACITY)
    tokens = torch.randn(1, 3, 16)
    stats = model(tokens, levels)
    patch_h = hilbert_index(levels.paths[:, 1:], levels.depths[:, 1:])
    patch_h = torch.where(levels.depths[:, 1:] < 0, torch.full_like(patch_h, torch.iinfo(torch.long).max), patch_h)
    expected = torch.argsort(patch_h, dim=-1, stable=True)
    assert torch.equal(model.pattern_encoder.last_order, expected)
    torch.testing.assert_close(stats.transformer_tokens, tokens[:, 1:])


def test_plugin_is_off_by_default() -> None:
    model = FractalCurveViT(
        FractalViTConfig(dim=16, heads=1, dim_head=16, num_classes=2, depth=0, rope_mode="none")
    )
    assert model.pattern_encoder is None
