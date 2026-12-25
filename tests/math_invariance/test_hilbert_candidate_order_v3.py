"""候选区域默认按 Hilbert 距离排序，不按输入顺序做 1D 卷积。

中心先量化到 ``2^L`` 网格，再取该网格上的 Hilbert 距离。
``forward_scored`` 未给出顺序时必须把这个置换传给 splitter。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.constants import HMFT_K_HARD_GLOBAL_POOL
from fractal_curve_vit.core.contract import FractalViTConfig
from fractal_curve_vit.core.curve_hilbert import HilbertCurve
from fractal_curve_vit.models.fractal_path import hilbert_order_from_boxes
from fractal_curve_vit.models.fractal_vit import FractalCurveViT


def test_order_matches_curve_distance_not_raster() -> None:
    boxes = torch.tensor(
        [
            [0, 0, 1, 1],
            [0, 1, 1, 2],
            [1, 0, 2, 1],
            [3, 3, 4, 4],
        ],
        dtype=torch.long,
    )
    order = hilbert_order_from_boxes(boxes, image_size=4, max_level=2)
    centers_x = (boxes[:, 0] + boxes[:, 2]) // 2
    centers_y = (boxes[:, 1] + boxes[:, 3]) // 2
    distance = HilbertCurve.xy_to_d_batch(4, centers_x, centers_y)
    expected = torch.argsort(distance, stable=True)
    assert torch.equal(order, expected)
    assert not torch.equal(order, torch.arange(4))


def test_forward_scored_passes_that_order() -> None:
    model = FractalCurveViT(
        FractalViTConfig(
            dim=8,
            heads=1,
            dim_head=8,
            num_classes=2,
            depth=0,
            conv_layers=1,
            use_batch_norm=False,
            rope_mode="none",
            override_num_tokens_k=HMFT_K_HARD_GLOBAL_POOL,
        )
    )
    seen: dict[str, torch.Tensor | None] = {}

    def record(scores, hard=None, uniform=None, hilbert_order=None, valid_mask=None):
        seen["order"] = None if hilbert_order is None else hilbert_order.detach().clone()
        return model.candidate_splitter.__class__.select_topk_ste_with_probs(
            model.candidate_splitter,
            scores,
            hard=hard,
            uniform=uniform,
            hilbert_order=hilbert_order,
            valid_mask=valid_mask,
        )

    model.candidate_splitter.select_topk_ste_with_probs = record
    boxes = torch.tensor(
        [[i, 0, i + 1, 1] for i in range(12)],
        dtype=torch.float32,
    )
    depths = torch.full((12,), 2)
    scores = torch.arange(12, dtype=torch.float32)
    images = torch.zeros(1, 3, 32, 32)
    model.forward_scored(images, boxes, depths, scores, hard=True)
    expected = hilbert_order_from_boxes(boxes, image_size=(32, 32), max_level=model.level_capacity)
    assert seen["order"] is not None
    assert torch.equal(seen["order"].squeeze(0), expected)
