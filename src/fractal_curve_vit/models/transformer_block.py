"""一层分形 Transformer。

    h = Attn(LayerNorm(x))
    x = x + h · σ(E[clamp(depth, 0, L)])
    x = x + FFN(x) · σ(E[clamp(depth, 0, L)])

FFN 自己做归一化，块内不再加第二层 LayerNorm。没有层级信息时，门取深度 0 的权重。
初始嵌入为 0，所以 σ(E[0]) = 1/2。
"""

from __future__ import annotations

import torch
from torch import nn

from fractal_curve_vit.models.manifold_attention import ManifoldNativeAttention
from fractal_curve_vit.models.swiglu import AdaptiveFractalFeedForward


class FractalTransformerBlock(nn.Module):
    """注意力前归一化，残差由同一个深度门缩放。"""

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        mlp_dim: int,
        dropout: float = 0.0,
        max_level: int = 8,
        ffn_type: str = "swiglu",
        macro_ratio: float = 0.5,
        macro_base: float = 1000.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.max_level = max_level
        self.norm1 = nn.LayerNorm(dim)
        self.attention = ManifoldNativeAttention(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            max_level=max_level,
            dropout=dropout,
            macro_ratio=macro_ratio,
            macro_base=macro_base,
        )
        self.ff = AdaptiveFractalFeedForward(
            dim=dim,
            hidden_dim=mlp_dim,
            dropout=dropout,
            max_level=max_level,
            ffn_type=ffn_type,
        )
        self._residual_gate = nn.Embedding(max_level + 1, 1)
        nn.init.zeros_(self._residual_gate.weight)

    def forward(
        self,
        x: torch.Tensor,
        levels_info: object | None = None,
        attention_mask: torch.Tensor | None = None,
        lca_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gate = self._gate(levels_info)
        hidden = self.attention(self.norm1(x), levels_info, attention_mask, lca_bias)
        mid = x + hidden * gate
        return mid + self.ff(mid) * gate

    def _gate(self, levels_info: object | None) -> torch.Tensor:
        if levels_info is None or levels_info.depths.numel() == 0:
            return torch.sigmoid(self._residual_gate.weight[0])
        depths = levels_info.depths.to(dtype=torch.long).clamp(0, self.max_level)
        return torch.sigmoid(self._residual_gate(depths))


__all__ = ["FractalTransformerBlock"]
