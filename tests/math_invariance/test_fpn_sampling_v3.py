"""FPN 层级与 ROI 采样密度。

文档分段是闭边界，不是半开桶：

    depth <= 2        → FPN 最粗层，sampling_ratio = 1
    2 < depth <= 4    → 中间层，sampling_ratio = 2
    depth > 4         → 最细层 FPN_0，sampling_ratio = 4
"""

from __future__ import annotations

import torch

from fractal_curve_vit.models.patch_embed import (
    HilbertNativePatchEmbed,
    fpn_level,
    sampling_ratio,
)


def test_closed_depth_bins() -> None:
    depths = torch.tensor([-1, 0, 2, 3, 4, 5, 8])
    torch.testing.assert_close(
        sampling_ratio(depths),
        torch.tensor([1, 1, 1, 2, 2, 4, 4]),
    )
    torch.testing.assert_close(
        fpn_level(depths, fpn_levels=3),
        torch.tensor([2, 2, 2, 1, 1, 0, 0]),
    )


def test_select_fpn_level_uses_documented_bins() -> None:
    embed = HilbertNativePatchEmbed(
        channels=3,
        dim=8,
        base_patch_size=4,
        max_level=8,
        conv_layers=3,
        use_batch_norm=False,
    )
    depths = torch.tensor([1, 2, 3, 4, 5])
    torch.testing.assert_close(
        embed._select_fpn_level(depths),
        torch.tensor([2, 2, 1, 1, 0]),
    )


def test_roi_align_receives_closed_sampling_ratio(monkeypatch) -> None:
    calls: list[dict] = []

    def fake_roi_align(features, boxes, output_size, spatial_scale, sampling_ratio, aligned):
        calls.append(
            {
                "ratio": int(sampling_ratio),
                "output_size": output_size,
                "spatial_scale": spatial_scale,
                "aligned": aligned,
            }
        )
        count, dim = boxes.shape[0], features.shape[1]
        return torch.zeros(count, dim, 1, 1)

    monkeypatch.setattr("torchvision.ops.roi_align", fake_roi_align)
    embed = HilbertNativePatchEmbed(
        channels=3,
        dim=8,
        base_patch_size=4,
        max_level=8,
        conv_layers=1,
        use_batch_norm=False,
    )
    features = torch.zeros(1, 8, 4, 4)
    boxes = torch.tensor([[0.0, 0.0, 0.0, 2.0, 2.0]] * 3)
    depths = torch.tensor([2, 4, 5])
    embed._dynamic_roi_align(features, boxes, depths)
    assert sorted(c["ratio"] for c in calls) == [1, 2, 4]
    # 文档 §1.2.4 的固定调用参数。
    for call in calls:
        assert tuple(call["output_size"]) == (1, 1)
        assert call["spatial_scale"] == 1.0
        assert call["aligned"] is True
