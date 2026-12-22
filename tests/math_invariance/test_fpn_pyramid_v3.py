"""FPN 金字塔的空间契约。

    FPN_0 = features
    FPN_l 的空间边长是 FPN_0 的 2^l 倍

浅层 token 从最粗的可用层取样，深层从 FPN_0 取样。
特征图变大后，框也按同样倍数放大，否则 ROI 会采错区域。
文档里的 ``features_l`` 没有定义，测试不要求加上一个未说明的项。
"""

from __future__ import annotations

import torch
from torch import nn

from fractal_curve_vit.models.patch_embed import (
    HilbertNativePatchEmbed,
    build_fpn_pyramid,
)


def test_pyramid_keeps_base_and_doubles_each_level() -> None:
    features = torch.arange(4, dtype=torch.float32).view(1, 1, 2, 2)
    conv = nn.Conv2d(1, 1, 3, padding=1, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0, 0, 1, 1] = 1.0
    pyramid = build_fpn_pyramid(features, [conv, conv, conv])
    assert len(pyramid) == 3
    torch.testing.assert_close(pyramid[0], features)
    assert pyramid[1].shape[-2:] == (4, 4)
    assert pyramid[2].shape[-2:] == (8, 8)
    torch.testing.assert_close(pyramid[1], features.repeat_interleave(2, -1).repeat_interleave(2, -2))


def test_shallow_depth_samples_coarser_map(monkeypatch) -> None:
    seen: list[tuple[int, torch.Tensor]] = []

    def fake_roi_align(features, boxes, output_size, spatial_scale, sampling_ratio, aligned):
        seen.append((features.shape[-1], boxes[:, 1:].detach().clone()))
        count, dim = boxes.shape[0], features.shape[1]
        return torch.zeros(count, dim, 1, 1)

    monkeypatch.setattr("torchvision.ops.roi_align", fake_roi_align)
    embed = HilbertNativePatchEmbed(
        channels=3,
        dim=4,
        base_patch_size=4,
        max_level=8,
        conv_layers=3,
        use_batch_norm=False,
    )
    pyramid = [
        torch.zeros(1, 4, 2, 2),
        torch.zeros(1, 4, 4, 4),
        torch.zeros(1, 4, 8, 8),
    ]
    boxes = torch.tensor([[0.0, 0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 2.0, 2.0]])
    depths = torch.tensor([1, 6])
    embed._dynamic_roi_align(pyramid, boxes, depths)
    by_width = {width: scaled for width, scaled in seen}
    assert 8 in by_width
    assert 2 in by_width
    torch.testing.assert_close(by_width[8], torch.tensor([[0.0, 0.0, 4.0, 4.0]]))
    torch.testing.assert_close(by_width[2], torch.tensor([[1.0, 1.0, 2.0, 2.0]]))
