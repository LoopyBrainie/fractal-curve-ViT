"""下采样 FPN 相对深度层级与 ROI 采样密度。

    fpn_level(d, L_fpn, ref_max_level) = clamp(ref_max_level - d, 0, L_fpn - 1)
    sampling_ratio: d <= 2 → 1, 2 < d <= 4 → 2, d > 4 → 4
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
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
        fpn_level(depths, fpn_levels=3, ref_max_level=4),
        torch.tensor([2, 2, 2, 1, 0, 0, 0]),
    )


def test_select_fpn_level_uses_relative_ref_max_level() -> None:
    cfg = FractalViTConfig(
        channels=3,
        dim=8,
        heads=1,
        dim_head=8,
        num_classes=2,
        base_patch_size=4,
        conv_layers=3,
        use_batch_norm=False,
        rope_mode="none",
    )
    embed = HilbertNativePatchEmbed(cfg, derive_static_spec(cfg))
    depths = torch.tensor([3, 4, 5, 6])
    torch.testing.assert_close(
        embed._select_fpn_level(depths),
        torch.tensor([2, 2, 1, 0]),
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
    features = torch.zeros(1, 8, 4, 4)
    boxes = torch.tensor([[0.0, 0.0, 0.0, 2.0, 2.0]] * 3)
    depths = torch.tensor([2, 4, 5])
    embed._dynamic_roi_align(features, boxes, depths)
    assert sorted(c["ratio"] for c in calls) == [1, 2, 4]
    for call in calls:
        assert tuple(call["output_size"]) == (1, 1)
        assert call["spatial_scale"] == 1.0
        assert call["aligned"] is True
