"""双轨共享数据增强管线：``clean``、``std``（Mixup+CutMix）、``dyadic``（Dyadic-4×4 Snapped CutMix）。"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def _one_hot_smooth(targets: Tensor, num_classes: int, label_smoothing: float) -> Tensor:
    off = label_smoothing / float(num_classes)
    on = 1.0 - label_smoothing + off
    out = targets.new_full((targets.shape[0], num_classes), off, dtype=torch.float32)
    out.scatter_(1, targets.unsqueeze(1), on)
    return out


def _snap_dyadic_box(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    width: int,
    height: int,
    grid_n: int = 4,
) -> tuple[int, int, int, int]:
    """将裁剪框吸附至 ``{0, 1/4, 2/4, 3/4, 1}`` 网格，空框回退夹紧 ``x2 = max(x2, x1 + 1)``。"""
    gx1 = int(round((x1 / max(1, width)) * grid_n))
    gy1 = int(round((y1 / max(1, height)) * grid_n))
    gx2 = int(round((x2 / max(1, width)) * grid_n))
    gy2 = int(round((y2 / max(1, height)) * grid_n))

    gx1 = max(0, min(gx1, grid_n - 1))
    gy1 = max(0, min(gy1, grid_n - 1))
    gx2 = max(gx1 + 1, min(gx2, grid_n))
    gy2 = max(gy1 + 1, min(gy2, grid_n))

    sx1 = int(round(gx1 * width / grid_n))
    sy1 = int(round(gy1 * height / grid_n))
    sx2 = int(round(gx2 * width / grid_n))
    sy2 = int(round(gy2 * height / grid_n))
    sx2 = max(sx2, sx1 + 1)
    sy2 = max(sy2, sy1 + 1)
    return sx1, sy1, min(sx2, width), min(sy2, height)


def apply_batch_augmentation(
    images: Tensor,
    targets: Tensor,
    *,
    num_classes: int,
    mode: str = "clean",
    label_smoothing: float = 0.1,
    mixup_alpha: float = 0.8,
    cutmix_alpha: float = 1.0,
) -> tuple[Tensor, Tensor]:
    """按 ``mode ∈ {'clean', 'std', 'dyadic'}`` 返回增强后的 ``(images, soft_targets [B, C])``。"""
    soft = _one_hot_smooth(targets, num_classes, label_smoothing)
    if mode == "clean" or images.shape[0] < 2:
        return images, soft
    if mode not in {"std", "dyadic"}:
        raise ValueError(f"aug mode must be 'clean', 'std' or 'dyadic', got {mode!r}")

    bsz, _, height, width = images.shape
    perm = torch.randperm(bsz, device=images.device)

    use_cutmix = bool(torch.rand(()) < 0.5)
    if not use_cutmix:
        # Mixup
        lam = float(torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().item())
        mixed = lam * images + (1.0 - lam) * images[perm]
        return mixed, lam * soft + (1.0 - lam) * soft[perm]

    # CutMix / Dyadic-4×4 Snapped CutMix
    lam = float(torch.distributions.Beta(cutmix_alpha, cutmix_alpha).sample().item())
    cut_rat = math.sqrt(max(0.0, 1.0 - lam))
    cut_w = int(width * cut_rat)
    cut_h = int(height * cut_rat)
    cx = int(torch.randint(0, width, (1,)).item())
    cy = int(torch.randint(0, height, (1,)).item())
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(width, cx + cut_w // 2)
    y2 = min(height, cy + cut_h // 2)

    if mode == "dyadic":
        x1, y1, x2, y2 = _snap_dyadic_box(x1, y1, x2, y2, width, height, grid_n=4)
    else:
        x2 = max(x2, min(width, x1 + 1))
        y2 = max(y2, min(height, y1 + 1))

    out = images.clone()
    out[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
    lam_adj = 1.0 - float((x2 - x1) * (y2 - y1)) / float(width * height)
    return out, lam_adj * soft + (1.0 - lam_adj) * soft[perm]


__all__ = ["_snap_dyadic_box", "apply_batch_augmentation"]
