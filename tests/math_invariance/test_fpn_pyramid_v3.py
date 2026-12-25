"""下采样 FPN 金字塔的空间契约。

    FPN_0 = features（最细）
    FPN_l 的空间边长逐级 2× 下采样（ceil_mode=True）

相对深度路由：``fpn_level(d, L_fpn, ref_max_level) = clamp(ref_max_level - d, 0, L_fpn - 1)``。
最细候选层 ``d = ref_max_level`` 采样 ``FPN_0``，较粗层采样下采样层，框按 ``1 / 2^level`` 缩放。
"""

from __future__ import annotations

import torch
from torch import nn

from fractal_curve_vit.models.patch_embed import (
    HilbertNativePatchEmbed,
    build_fpn_pyramid,
)


def test_pyramid_keeps_base_and_halves_each_level() -> None:
    features = torch.arange(64, dtype=torch.float32).view(1, 1, 8, 8)
    conv = nn.Conv2d(1, 1, 3, padding=1, bias=False)
    with torch.no_grad():
        conv.weight.zero_()
        conv.weight[0, 0, 1, 1] = 1.0
    pyramid = build_fpn_pyramid(features, [nn.Identity(), conv, conv])
    assert len(pyramid) == 3
    torch.testing.assert_close(pyramid[0], features)
    assert pyramid[1].shape[-2:] == (4, 4)
    assert pyramid[2].shape[-2:] == (2, 2)
    expected_l1 = torch.nn.functional.avg_pool2d(features, kernel_size=2, stride=2, ceil_mode=True)
    torch.testing.assert_close(pyramid[1], expected_l1)


def test_shallow_depth_samples_coarser_downsampled_map(monkeypatch) -> None:
    seen: list[tuple[int, torch.Tensor]] = []

    def fake_roi_align(features, boxes, output_size, spatial_scale, sampling_ratio, aligned):
        seen.append((features.shape[-1], boxes[:, 1:].detach().clone()))
        count, dim = boxes.shape[0], features.shape[1]
        return torch.zeros(count, dim, 1, 1)

    from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec

    monkeypatch.setattr("torchvision.ops.roi_align", fake_roi_align)
    cfg = FractalViTConfig(
        channels=3,
        dim=4,
        heads=1,
        dim_head=4,
        num_classes=2,
        base_patch_size=4,
        conv_layers=3,
        use_batch_norm=False,
        rope_mode="none",
    )
    embed = HilbertNativePatchEmbed(cfg, derive_static_spec(cfg))
    pyramid = [
        torch.zeros(1, 4, 8, 8),  # FPN_0 (finest)
        torch.zeros(1, 4, 4, 4),  # FPN_1
        torch.zeros(1, 4, 2, 2),  # FPN_2 (coarsest)
    ]
    boxes = torch.tensor([[0.0, 0.0, 0.0, 4.0, 4.0], [0.0, 2.0, 2.0, 4.0, 4.0]])
    depths = torch.tensor([1, 6])  # 6 -> level 0 (8x8), 1 -> level 2 (2x2)
    embed._dynamic_roi_align(pyramid, boxes, depths, ref_max_level=6)
    by_width = {width: scaled for width, scaled in seen}
    assert 2 in by_width
    assert 8 in by_width
    torch.testing.assert_close(by_width[2], torch.tensor([[0.0, 0.0, 1.0, 1.0]]))
    torch.testing.assert_close(by_width[8], torch.tensor([[2.0, 2.0, 4.0, 4.0]]))
