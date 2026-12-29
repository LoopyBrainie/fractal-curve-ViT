"""Stage 5: 无偏置 ``RMSNorm`` + 默认 ``SwiGLU(bias=False)`` / 可选方差距对齐 ``GELU``。"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from fractal_curve_vit.core.constants import (
    SWIGLU_MLP_RATIO,
    TENSOR_CORE_ALIGNMENT,
)
from fractal_curve_vit.core.contract import FFNType


def align_hidden_dim(value: int, multiple: int = TENSOR_CORE_ALIGNMENT) -> int:
    """向上对齐到 ``multiple``。``0`` 保持为 0。"""
    if multiple < 1:
        raise ValueError(f"multiple must be positive, got {multiple}")
    return ((value + multiple - 1) // multiple) * multiple


def tensor_core_mlp_dim(dim: int) -> int:
    """``align_up(int(dim * SWIGLU_MLP_RATIO), TENSOR_CORE_ALIGNMENT)``。"""
    return align_hidden_dim(int(dim * SWIGLU_MLP_RATIO))


class SwiGLUFFN(nn.Module):
    """``W_out(SiLU(W_gate x) ⊙ W_value x)``，构造期强制校验 64 对齐。"""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if hidden_dim < 1:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if hidden_dim % TENSOR_CORE_ALIGNMENT != 0:
            raise ValueError(
                f"SwiGLUFFN hidden_dim ({hidden_dim}) must be a multiple of "
                f"TENSOR_CORE_ALIGNMENT ({TENSOR_CORE_ALIGNMENT})"
            )
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.w_gate = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.w_value = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.w_out = nn.Linear(self.hidden_dim, dim, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.w_gate(x)) * self.w_value(x)
        return self.dropout(self.w_out(hidden))


class AdaptiveFractalFeedForward(nn.Module):
    """无偏置 ``RMSNorm`` 之后走 ``SwiGLU(bias=False)`` 或 ``GELU(bias=False)``。"""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        ffn_type: FFNType = "swiglu",
        bias: bool = False,
        align_gelu_variance: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.ffn_type: FFNType = ffn_type
        self.align_gelu_variance = align_gelu_variance
        self.norm = nn.RMSNorm(dim)
        if ffn_type == "swiglu":
            self.swiglu: SwiGLUFFN | None = SwiGLUFFN(dim, hidden_dim, dropout, bias=bias)
            self.main_net: nn.Sequential | None = None
        elif ffn_type == "gelu":
            self.swiglu = None
            w_out = nn.Linear(hidden_dim, dim, bias=bias)
            if align_gelu_variance:
                with torch.no_grad():
                    w_out.weight.mul_(1.0 / math.sqrt(3.5))
            self.main_net = nn.Sequential(
                nn.Linear(dim, hidden_dim, bias=bias),
                nn.GELU(),
                nn.Dropout(dropout),
                w_out,
                nn.Dropout(dropout),
            )
        else:
            raise ValueError(f"ffn_type must be 'gelu' or 'swiglu', got {ffn_type!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(x)
        if self.swiglu is not None:
            return self.swiglu(normalized)
        if self.main_net is None:
            raise RuntimeError("FFN main path is missing")
        return self.main_net(normalized)


__all__ = [
    "AdaptiveFractalFeedForward",
    "FFNType",
    "SwiGLUFFN",
    "align_hidden_dim",
    "tensor_core_mlp_dim",
]
