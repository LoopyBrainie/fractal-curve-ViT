"""R7-A AlphaModulator：深度相关的 logit 缩放。

公式取 R7 设计文档（2026-06-11）::

    alpha_bounded = 2·tanh(alpha_raw/2) ∈ (−2, 2)，alpha_raw 初始 0
    rho = 1 + alpha_bounded·(H/H_max − 0.5)
    rho = clamp(rho, min=EPS, max=2.0)   # R7-ORACLE Q4 决策 B：防御性安全网
    M = rho · logit_scale

alpha_raw=0 → rho=1 → M=logit_scale（恒等）。H 是 batch 平均有效深度，H_max=max_level。
alpha>0 浅层缩小、深层放大；alpha<0 反之。
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from fractal_curve_vit.core.constants import EPS


class AlphaModulator(nn.Module):
    """``M = clamp(1 + 2tanh(alpha_raw/2)·(H/H_max − 0.5), EPS, 2) · logit_scale``。"""

    def __init__(self, logit_scale: float = 1.0, eps: float = EPS) -> None:
        super().__init__()
        self.logit_scale = float(logit_scale)
        self.eps = eps
        self.alpha_raw = nn.Parameter(torch.zeros(1))

    def alpha_bounded(self) -> Tensor:
        return 2.0 * torch.tanh(self.alpha_raw / 2.0)

    def forward(self, H: Tensor, H_max: float) -> Tensor:
        ratio = H / max(float(H_max), 1.0)
        rho = 1.0 + self.alpha_bounded() * (ratio - 0.5)
        rho = rho.clamp(min=self.eps, max=2.0)
        return rho * self.logit_scale


__all__ = ["AlphaModulator"]
