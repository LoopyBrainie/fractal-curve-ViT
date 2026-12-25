"""插值池化与 ROI 使用同一套相对深度下采样选层。

最细层 ``d = ref_max_level`` 采样 ``FPN_0``，较粗层采样下采样层；
框按 ``1 / 2^level`` 缩小后再归一化，常数特征图上的采样值等于该层填充值。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed


def test_interpolated_pool_follows_fpn_level() -> None:
    embed = HilbertNativePatchEmbed(
        channels=3,
        dim=4,
        base_patch_size=4,
        max_level=6,
        conv_layers=3,
        use_batch_norm=False,
        use_interpolated_pooling=True,
    )
    pyramid = [
        torch.full((1, 1, 8, 8), 1.0),  # FPN_0 (finest)
        torch.full((1, 1, 4, 4), 2.0),  # FPN_1
        torch.full((1, 1, 2, 2), 3.0),  # FPN_2 (coarsest)
    ]
    boxes = torch.tensor(
        [
            [0.0, 0.0, 0.0, 4.0, 4.0],
            [0.0, 0.0, 0.0, 4.0, 4.0],
        ]
    )
    depths = torch.tensor([1, 6])  # 1 -> FPN_2 (3.0), 6 -> FPN_0 (1.0)
    pooled = embed._interpolated_pool(pyramid, boxes, depths, ref_max_level=6)
    torch.testing.assert_close(pooled[:, 0], torch.tensor([3.0, 1.0]))
