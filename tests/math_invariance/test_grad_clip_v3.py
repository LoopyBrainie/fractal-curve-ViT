"""动态梯度裁剪阈值。

    clip_norm = GRAD_CLIP_BASE_NORM * (current_lr / base_lr)

结果落在 ``[GRAD_CLIP_MIN_NORM, GRAD_CLIP_MAX_NORM] = [0.5, 2.0]``。
基准学习率上的阈值是 1。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.constants import (
    GRAD_CLIP_BASE_LR,
    GRAD_CLIP_BASE_NORM,
    dynamic_grad_clip_norm,
)


def test_clip_norm_scales_with_learning_rate_and_stays_bounded() -> None:
    base = dynamic_grad_clip_norm(GRAD_CLIP_BASE_LR)
    torch.testing.assert_close(base, torch.tensor(GRAD_CLIP_BASE_NORM))

    interior = dynamic_grad_clip_norm(GRAD_CLIP_BASE_LR * 1.5)
    torch.testing.assert_close(interior, torch.tensor(1.5))

    too_high = dynamic_grad_clip_norm(GRAD_CLIP_BASE_LR * 10)
    too_low = dynamic_grad_clip_norm(GRAD_CLIP_BASE_LR * 0.1)
    torch.testing.assert_close(too_high, torch.tensor(2.0))
    torch.testing.assert_close(too_low, torch.tensor(0.5))

    rates = torch.tensor([GRAD_CLIP_BASE_LR, GRAD_CLIP_BASE_LR * 1.5])
    torch.testing.assert_close(dynamic_grad_clip_norm(rates), torch.tensor([1.0, 1.5]))
