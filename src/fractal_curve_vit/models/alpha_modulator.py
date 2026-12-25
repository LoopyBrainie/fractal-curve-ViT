"""R7-A AlphaModulator：深度相关的 logit 缩放。

    alpha_bounded = 2·tanh(alpha_raw/2) ∈ (−2, 2)，alpha_raw 初始 0
    rho = 1 + alpha_bounded·(H/H_max − 0.5)
    rho = clamp(rho, min=EPS, max=2.0)
    M = rho · logit_scale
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

    def forward(self, H: Tensor, H_max: float | Tensor) -> Tensor:
        h_max_t = torch.as_tensor(H_max, device=H.device, dtype=torch.float32).clamp(min=1.0)
        ratio = H.to(dtype=torch.float32) / h_max_t
        rho = 1.0 + self.alpha_bounded().to(dtype=torch.float32) * (ratio - 0.5)
        rho = rho.clamp(min=self.eps, max=2.0)
        return rho * self.logit_scale


__all__ = ["AlphaModulator"]
