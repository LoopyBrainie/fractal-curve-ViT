"""一层分形 Transformer。

    h = Attn(LayerNorm(x))
    x = x + DropPath(h · gate)
    x = x + DropPath(FFN(x) · gate)
"""

from __future__ import annotations

import torch
from torch import nn

from fractal_curve_vit.core.contract import FFNType, RopeMode, StaticModelSpec
from fractal_curve_vit.models.manifold_attention import ManifoldNativeAttention
from fractal_curve_vit.models.swiglu import AdaptiveFractalFeedForward


class DropPath(nn.Module):
    """按样本随机失活残差分支（Stochastic Depth），零图断裂。"""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        if not (0.0 <= drop_prob < 1.0):
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}")
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class FractalTransformerBlock(nn.Module):
    """注意力前归一化，FFN 自带归一化，支持 DropPath、残差门开关与 Value 流 STE 门。"""

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        static_spec: StaticModelSpec,
        *,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        ffn_type: FFNType = "swiglu",
        rope_mode: RopeMode = "dual",
        use_residual_gate: bool = True,
        use_value_ste_gate: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.level_capacity = static_spec.level_capacity
        self.use_residual_gate = use_residual_gate
        self.norm1 = nn.LayerNorm(dim)
        self.attention = ManifoldNativeAttention(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            static_spec=static_spec,
            dropout=dropout,
            rope_mode=rope_mode,
            use_value_ste_gate=use_value_ste_gate,
        )
        self.ff = AdaptiveFractalFeedForward(
            dim=dim,
            hidden_dim=static_spec.mlp_dim,
            dropout=dropout,
            ffn_type=ffn_type,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        if use_residual_gate:
            self._residual_gate: nn.Embedding | None = nn.Embedding(self.level_capacity + 1, 1)
            nn.init.zeros_(self._residual_gate.weight)
        else:
            self._residual_gate = None

    def forward(
        self,
        x: torch.Tensor,
        levels_info: object | None = None,
        attention_mask: torch.Tensor | None = None,
        lca_bias: torch.Tensor | None = None,
        value_ste_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gate = self._gate(levels_info)
        hidden = self.attention(
            self.norm1(x), levels_info, attention_mask, lca_bias, value_ste_gate=value_ste_gate
        )
        mid = x + self.drop_path(hidden * gate)
        return mid + self.drop_path(self.ff(mid) * gate)

    def _gate(self, levels_info: object | None) -> torch.Tensor | float:
        if self._residual_gate is None:
            return 1.0
        if levels_info is None or levels_info.depths.numel() == 0:
            return torch.sigmoid(self._residual_gate.weight[0])
        depths = levels_info.depths.to(dtype=torch.long).clamp(0, self.level_capacity)
        return torch.sigmoid(self._residual_gate(depths))


__all__ = ["DropPath", "FractalTransformerBlock"]
