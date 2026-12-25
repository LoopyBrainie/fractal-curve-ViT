"""候选区域按 H1SS 硬选择进入图像前向。

K 等于 ``HMFT_K_HARD_GLOBAL_POOL``。恒等 Hilbert 核时，选中的就是分数最高的 K 个。
没有区域打分公式，所以分数由调用方给出；选择本身不能再把全部分候选都送进分类头。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.constants import HMFT_K_HARD_GLOBAL_POOL
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.models.hilbert_splitter import HilbertOptimalSplitter, selected_indices
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed


def test_hard_selection_is_topk_and_limits_image_tokens() -> None:
    assert HMFT_K_HARD_GLOBAL_POOL == 8
    splitter = HilbertOptimalSplitter()
    scores = torch.tensor([0.1, 9, 0.2, 8, 0.3, 7, 0.4, 6, 0.5, 5, 0.6, 4], dtype=torch.float32)
    chosen = selected_indices(splitter, scores, hard=True)
    expected = scores.topk(8).indices
    assert chosen.numel() == 8
    assert torch.equal(chosen.sort().values, expected.sort().values)

    embed = HilbertNativePatchEmbed(
        channels=3,
        dim=8,
        base_patch_size=4,
        max_level=2,
        conv_layers=1,
        use_batch_norm=False,
    )
    model = FractalCurveViT(
        dim=8,
        heads=1,
        dim_head=8,
        num_classes=2,
        depth=0,
        max_level=2,
        patch_embed=embed,
    )
    boxes = torch.stack(
        [
            torch.tensor([i * 2, 0, i * 2 + 1, 1], dtype=torch.float32)
            for i in range(12)
        ]
    )
    depths = torch.full((12,), 2)
    images = torch.zeros(1, 3, 32, 32)
    stats = model.forward_scored(images, boxes, depths, scores, hard=True)
    assert torch.equal(stats.num_tokens, torch.tensor([8]))
