"""Stage 5: 无偏置 ``FractalTransformerBlock``、深度自适应 ``LayerScale`` 与只读 ``probe_child_weights``。"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from fractal_curve_vit.core.contract import FFNType, StaticModelSpec
from fractal_curve_vit.models.fractal_path import FractalGeometry
from fractal_curve_vit.models.manifold_attention import ManifoldNativeAttention
from fractal_curve_vit.models.swiglu import AdaptiveFractalFeedForward


class DropPath(nn.Module):
    """按样本随机失活残差分支（Stochastic Depth），零图断裂。"""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        if not (0.0 <= drop_prob < 1.0):
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}")
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class FractalTransformerBlock(nn.Module):
    """无偏置 RMSNorm + 逐通道 LayerScale（``1 / √(2L)``）+ ``valid_mask`` 残差回写。"""

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        static_spec: StaticModelSpec,
        *,
        num_layers: int = 12,
        dropout: float = 0.0,
        drop_path: float = 0.0,
        ffn_type: FFNType = "swiglu",
        use_tree_bias: bool = False,
        use_attn_measure_bias: bool = False,
        align_gelu_variance: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.norm1 = nn.RMSNorm(dim)
        self.attention = ManifoldNativeAttention(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            static_spec=static_spec,
            dropout=dropout,
            use_tree_bias=use_tree_bias,
            use_attn_measure_bias=use_attn_measure_bias,
        )
        self.ff = AdaptiveFractalFeedForward(
            dim=dim,
            hidden_dim=static_spec.mlp_dim,
            dropout=dropout,
            ffn_type=ffn_type,
            align_gelu_variance=align_gelu_variance,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        gamma_0 = 1.0 / math.sqrt(2.0 * float(max(1, num_layers)))
        self.gamma_attn = nn.Parameter(torch.full((dim,), gamma_0, dtype=torch.float32))
        self.gamma_ffn = nn.Parameter(torch.full((dim,), gamma_0, dtype=torch.float32))

    def forward(
        self,
        x: Tensor,
        geom: FractalGeometry,
        attention_mask: Tensor | None = None,
        tree_dist: Tensor | None = None,
        measure_beta: Tensor | None = None,
    ) -> Tensor:
        valid = (geom.depths >= 0).to(dtype=x.dtype).unsqueeze(-1)
        g_attn = self.gamma_attn.to(dtype=x.dtype)
        g_ffn = self.gamma_ffn.to(dtype=x.dtype)

        attn_out = self.attention(
            self.norm1(x), geom, attention_mask, tree_dist, measure_beta=measure_beta
        )
        mid = x + self.drop_path(attn_out * g_attn) * valid
        ff_out = self.ff(mid)
        return mid + self.drop_path(ff_out * g_ffn) * valid

    @torch.no_grad()
    def probe_child_weights(
        self,
        x_children_detached: Tensor,
        child_geom: FractalGeometry,
        probe_tokens_detached: Tensor,
        probe_prior_weights: Tensor | None = None,
    ) -> Tensor:
        """``@torch.no_grad()`` 纯只读虚拟注意力探测，返回 4 兄弟单纯形权重 ``[B, N_int, 4]``。

        - ``pool="cls"``: ``probe_tokens_detached`` 为 ``[B, 1, D]``（``R_probe = I``）；
        - ``pool="measure"``: ``probe_tokens_detached`` 为 ``[B, K, D]``，先按
          ``probe_prior_weights [B, K]`` 线性加权聚合为 ``u_agg [B, 1, D]``（因 ``qkv`` 为
          ``bias=False`` 严格线性），与 ``pool="cls"`` 共用同一 ``d=0 (R=I)`` 查询路径。
        - 多头归约：逐头 ``softmax(dim=-1)`` 得 ``[B, H, N_int, 4]``，再沿 ``H`` 维取算术均值。
        """
        bsz, n_int, four, dim = x_children_detached.shape
        u_probe = self.norm1(probe_tokens_detached)
        if probe_prior_weights is not None:
            w_p = probe_prior_weights.to(device=u_probe.device, dtype=u_probe.dtype)
            u_agg = torch.einsum("bk,bkd->bd", w_p, u_probe).unsqueeze(1)
        else:
            u_agg = u_probe[:, :1]

        cls_g = FractalGeometry.cls_sentinel(
            batch_size=bsz,
            phys_half_dim=child_geom.cos_phi.shape[-1],
            l_active=child_geom.q_loc.shape[-1],
            device=u_agg.device,
        )
        # q: [B, H, 1, dim_head]
        q = self.attention._prepare_qk(u_agg, cls_g, query_only=True)
        tau = self.attention._head_tau(q.device).to(dtype=q.dtype)
        q = q * tau * self.attention.scale

        # 展平 [B, N_int*4, D] 共享私有 _prepare_qk(key_only=True) 仅计算 K
        u_ch = self.norm1(x_children_detached).reshape(bsz, n_int * four, dim)
        g_flat = FractalGeometry(
            cx_cy=child_geom.cx_cy.reshape(n_int * four, 2).unsqueeze(0).expand(bsz, -1, -1),
            cos_phi=child_geom.cos_phi.reshape(n_int * four, -1).unsqueeze(0).expand(bsz, -1, -1),
            sin_phi=child_geom.sin_phi.reshape(n_int * four, -1).unsqueeze(0).expand(bsz, -1, -1),
            q_loc=child_geom.q_loc.reshape(n_int * four, -1).unsqueeze(0).expand(bsz, -1, -1),
            depths=child_geom.depths.reshape(n_int * four).unsqueeze(0).expand(bsz, -1),
            root_id=child_geom.root_id.reshape(n_int * four).unsqueeze(0).expand(bsz, -1),
            std_quads=(
                child_geom.std_quads.reshape(n_int * four, -1).unsqueeze(0).expand(bsz, -1, -1)
                if child_geom.std_quads is not None
                else None
            ),
        )
        k_flat = self.attention._prepare_qk(u_ch, g_flat, key_only=True)
        k = k_flat.view(bsz, self.attention.heads, n_int, four, self.attention.dim_head)

        # 点积 -> [B, H, N_int, 4]，同深度兄弟 -μ_h·d·ln4 与 d_forest(d=0, c_q)≡0 严格抵消
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            q32 = q.to(dtype=torch.float32).unsqueeze(3)  # [B, H, 1, 1, d_h]
            k32 = k.to(dtype=torch.float32)  # [B, H, N_int, 4, d_h]
            logits = (q32 * k32).sum(dim=-1)  # [B, H, N_int, 4]
            probs = F.softmax(logits, dim=-1)  # [B, H, N_int, 4]
            return probs.mean(dim=1)  # [B, N_int, 4]


__all__ = ["DropPath", "FractalTransformerBlock"]
