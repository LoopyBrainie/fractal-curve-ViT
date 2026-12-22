"""插值池化与 ROI 使用同一套深度选层。

浅层采样最粗的 FPN 图，深层采样 FPN_0。框按 ``2^level`` 放大后再归一化，
所以常数特征图上的采样值等于该层的填充值。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed


def test_interpolated_pool_follows_fpn_level() -> None:
    embed = HilbertNativePatchEmbed(
        channels=3,
        dim=4,
        base_patch_size=4,
        max_level=8,
        conv_layers=3,
        use_batch_norm=False,
        use_interpolated_pooling=True,
    )
    pyramid = [
        torch.full((1, 1, 2, 2), 1.0),
        torch.full((1, 1, 4, 4), 2.0),
        torch.full((1, 1, 8, 8), 3.0),
    ]
    boxes = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0, 1.0],
        ]
    )
    depths = torch.tensor([1, 6])
    pooled = embed._interpolated_pool(pyramid, boxes, depths)
    torch.testing.assert_close(pooled[:, 0], torch.tensor([3.0, 1.0]))
