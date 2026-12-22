"""可选模式插件使用 Hilbert 索引的稳定排序，而不是光栅顺序。

    order = argsort(H(path, depth))
    output = Encoder(tokens, order)

默认关闭。打开时，插件看到的置换必须等于这个排序。
"""

from __future__ import annotations

import torch
from torch import nn

from fractal_curve_vit.core.levels_info import LevelsInfo, hilbert_index
from fractal_curve_vit.models.fractal_vit import FractalCurveViT


class _Recorder(nn.Module):
    def forward(self, tokens: torch.Tensor, hilbert_order: torch.Tensor) -> torch.Tensor:
        self.last_order = hilbert_order.detach().clone()
        return tokens


def test_plugin_receives_stable_hilbert_order() -> None:
    model = FractalCurveViT(
        dim=16,
        heads=1,
        dim_head=16,
        num_classes=2,
        depth=0,
        max_level=2,
        use_pattern_plugin=True,
    )
    model.pattern_encoder = _Recorder()
    data = torch.tensor(
        [
            [
                [0, 0, 0],
                [1, 0, 1],
                [0, 0, 1],
            ]
        ],
        dtype=torch.long,
    )
    levels = LevelsInfo(data, max_level=2)
    tokens = torch.randn(1, 3, 16)
    stats = model(tokens, levels)
    expected = torch.argsort(hilbert_index(levels.paths, levels.depths), dim=-1, stable=True)
    assert torch.equal(model.pattern_encoder.last_order, expected)
    torch.testing.assert_close(stats.transformer_tokens, tokens[:, 1:])


def test_plugin_is_off_by_default() -> None:
    model = FractalCurveViT(dim=16, heads=1, dim_head=16, num_classes=2, depth=0, max_level=2)
    assert model.pattern_encoder is None
