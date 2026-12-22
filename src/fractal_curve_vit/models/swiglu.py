"""SwiGLU 前馈。

实际前向，而不是源文件头里已经不再执行的深度混合::

    hidden = align_up(hidden_dim, 64)
    SwiGLU(x) = Dropout(W_out(SiLU(W_gate x) ⊙ W_value x))
    Adaptive(x) = FFN(LayerNorm(x))

``levels_info`` 保留在签名里，不参与计算。隐藏维向上对齐到 64，便于 Tensor Core。
GELU 兼容路径不对隐藏维做对齐。
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


FFNType = Literal["gelu", "swiglu"]


MLP_RATIO = 8 / 3
TENSOR_CORE_ALIGNMENT = 64


def align_hidden_dim(value: int, multiple: int = TENSOR_CORE_ALIGNMENT) -> int:
    """向上对齐到 ``multiple``。``0`` 保持为 0。"""
    if multiple < 1:
        raise ValueError(f"multiple must be positive, got {multiple}")
    return ((value + multiple - 1) // multiple) * multiple


def tensor_core_mlp_dim(dim: int) -> int:
    """``align_up(int(dim * 8 / 3), 64)``。"""
    return align_hidden_dim(int(dim * MLP_RATIO))


class SwiGLUFFN(nn.Module):
    """``W_out(SiLU(W_gate x) ⊙ W_value x)``。"""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.hidden_dim = align_hidden_dim(hidden_dim)
        self.w_gate = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.w_value = nn.Linear(dim, self.hidden_dim, bias=bias)
        self.w_out = nn.Linear(self.hidden_dim, dim, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.w_gate(x)) * self.w_value(x)
        return self.dropout(self.w_out(hidden))


class AdaptiveFractalFeedForward(nn.Module):
    """LayerNorm 之后走 SwiGLU 或 GELU。不把残差加回输入。"""

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        dropout: float = 0.0,
        max_level: int = 8,
        ffn_type: FFNType = "swiglu",
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim
        self.max_level = max_level
        self.ffn_type = ffn_type
        self.norm = nn.LayerNorm(dim)
        if ffn_type == "swiglu":
            self.swiglu: SwiGLUFFN | None = SwiGLUFFN(dim, hidden_dim, dropout, bias=bias)
            self.main_net: nn.Sequential | None = None
        elif ffn_type == "gelu":
            self.swiglu = None
            self.main_net = nn.Sequential(
                nn.Linear(dim, hidden_dim, bias=bias),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, dim, bias=bias),
                nn.Dropout(dropout),
            )
        else:
            raise ValueError(f"ffn_type must be 'gelu' or 'swiglu', got {ffn_type!r}")

    def forward(self, x: torch.Tensor, levels_info: object | None = None) -> torch.Tensor:
        del levels_info
        normalized = self.norm(x)
        if self.swiglu is not None:
            return self.swiglu(normalized)
        if self.main_net is None:
            raise RuntimeError("FFN main path is missing")
        return self.main_net(normalized)


__all__ = [
    "AdaptiveFractalFeedForward",
    "SwiGLUFFN",
    "MLP_RATIO",
    "align_hidden_dim",
    "tensor_core_mlp_dim",
]
