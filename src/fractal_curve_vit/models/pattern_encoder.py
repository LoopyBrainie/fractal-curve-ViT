"""Hilbert 序上的多尺度 1D 模式编码。

    t̃ = Tokens[σ_H]
    f^(w) = Pointwise(DepthwiseConv1D_w(t̃))
    f = scale · Linear([f^(w)])

卷积在 Hilbert 序上计算，结果散回原来的 token 序。默认窗口 (3, 7, 15)。
"""

from __future__ import annotations

import torch
from torch import nn


class HilbertPatternEncoder(nn.Module):
    """按 Hilbert 序做深度可分离卷积，再融合成输出维度。"""

    def __init__(
        self,
        dim: int,
        window_sizes: tuple[int, ...] = (3, 7, 15),
        out_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if any(width % 2 == 0 for width in window_sizes):
            raise ValueError(f"window sizes must be odd, got {window_sizes}")
        self.dim = dim
        self.window_sizes = tuple(window_sizes)
        self.out_dim = dim if out_dim is None else out_dim
        self.dropout = dropout
        self.convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(dim, dim, width, padding=width // 2, groups=dim),
                    nn.Conv1d(dim, dim, 1),
                )
                for width in self.window_sizes
            ]
        )
        self.fusion = nn.Linear(dim * len(self.window_sizes), self.out_dim)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, tokens: torch.Tensor, hilbert_order: torch.Tensor) -> torch.Tensor:
        batch, length, dim = tokens.shape
        order = hilbert_order if hilbert_order.ndim == 2 else hilbert_order.expand(batch, -1)
        if order.shape[-1] != length:
            raise ValueError(
                f"hilbert_order length {order.shape[-1]} does not match tokens {length}"
            )
        index = order.unsqueeze(-1).expand(batch, length, dim)
        ordered = tokens.gather(1, index).transpose(1, 2)
        windows = [branch(ordered).transpose(1, 2) for branch in self.convs]
        fused = self.fusion(torch.cat(windows, dim=-1)) * self.scale
        if self.dropout > 0:
            fused = nn.functional.dropout(fused, self.dropout, self.training)
        restored = torch.empty_like(fused)
        restored.scatter_(1, order.unsqueeze(-1).expand_as(fused), fused)
        return restored


__all__ = ["HilbertPatternEncoder"]
