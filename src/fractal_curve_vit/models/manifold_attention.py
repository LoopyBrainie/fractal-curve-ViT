"""Stage 4 & 5: ``ManifoldNativeAttention``（无偏置投影、分场无参 QK-RMSNorm、私有核共享）。

- ``qkv`` 与 ``proj`` 统一 ``bias=False``；
- 静态守卫（``phys_dim > 0`` / ``topo_dim > 0``）参数自由 Split-Field Active ``QK-RMSNorm``；
- 私有方法 ``_head_tau()`` 与 ``_prepare_qk(u, geom, query_only=...)`` 供 ``forward`` 与
  ``FractalTransformerBlock.probe_child_weights`` 共用，降低两者实现漂移风险；
- 支持逐头对数温度 ``log_tau``（上限 ``ATTN_TAU_MAX = 12.5``）、可选测度斜率 ``μ_h``
  （含规范 CLS 面积锚定与 ``b_cls_h``）及可选无折点森林测地 ALiBi ``-softplus(alpha_h) * d_forest``。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from fractal_curve_vit.core.constants import (
    ATTENTION_MASK_FILL,
    ATTN_TAU_MAX,
    EPS,
    ROPE_CARTESIAN_THETA,
    TREE_BIAS_ALPHA_INIT,
)
from fractal_curve_vit.core.contract import StaticModelSpec
from fractal_curve_vit.models.fractal_path import FractalGeometry, tree_geodesic_distance
from fractal_curve_vit.models.fractal_rope import Cartesian2DRoPE, DirectionAwareSubspacedRoPE


def attention_mask_from_depths(depths: Tensor) -> Tensor:
    """``[B, S]`` 深度转换为 ``[B, 1, 1, S]`` 布尔掩码（``True`` 表示允许关注）。"""
    if depths.ndim != 2:
        raise ValueError(f"depths must be [B, S], got {tuple(depths.shape)}")
    return (depths >= 0)[:, None, None, :]


def _rms_norm_param_free(x: Tensor, eps: float = EPS) -> Tensor:
    """无逐元素权重的参数自由 RMSNorm（保持 SO(2) 各向同性）。"""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        x32 = x.to(dtype=torch.float32)
        rms = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + eps)
        return (x32 * rms).to(dtype=x.dtype)


class ManifoldNativeAttention(nn.Module):
    """无偏置分场 QK-RMSNorm + 8 态 D4 Dual RoPE + 可选森林测地 ALiBi / 测度偏置。"""

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        static_spec: StaticModelSpec,
        *,
        dropout: float = 0.0,
        use_tree_bias: bool = False,
        use_attn_measure_bias: bool = False,
    ) -> None:
        super().__init__()
        if heads < 1:
            raise ValueError(f"heads must be positive, got {heads}")

        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.l_active = static_spec.l_active
        self.cand_max_capacity = static_spec.cand_max_capacity
        self.phys_dim = static_spec.phys_dim
        self.topo_dim = static_spec.topo_dim
        self.rope_grid_scale = static_spec.rope_grid_scale
        self.inner_dim = heads * dim_head
        self.scale = dim_head ** -0.5
        self.use_tree_bias = use_tree_bias
        self.use_attn_measure_bias = use_attn_measure_bias

        self.qkv = nn.Linear(dim, self.inner_dim * 3, bias=False)
        self.proj = nn.Linear(self.inner_dim, dim, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)

        # 逐头可学习对数温度 log_tau_h（1D 参数自动归入 no_decay）
        self.log_tau = nn.Parameter(torch.zeros(heads, dtype=torch.float32))

        # 可选注意力测度斜率同伦参数 μ_eff = beta * (1 + delta_mu_h) 与 CLS 偏置 b_cls_h（1D 自动入 no_decay）
        if use_attn_measure_bias:
            self.delta_mu_h: nn.Parameter | None = nn.Parameter(
                torch.zeros(heads, dtype=torch.float32)
            )
            self.b_cls_h: nn.Parameter | None = nn.Parameter(
                torch.zeros(heads, dtype=torch.float32)
            )
        else:
            self.delta_mu_h = None
            self.b_cls_h = None

        # 可选无折点森林测地 ALiBi 斜率参数 alpha_h（-softplus(alpha_h) * d_forest）
        if use_tree_bias:
            self.alpha_h: nn.Parameter | None = nn.Parameter(
                torch.full((heads,), TREE_BIAS_ALPHA_INIT, dtype=torch.float32)
            )
        else:
            self.alpha_h = None

        self.rope_cartesian: Cartesian2DRoPE | None = (
            Cartesian2DRoPE(dim=self.phys_dim, theta=ROPE_CARTESIAN_THETA)
            if self.phys_dim > 0
            else None
        )
        self.rope_fractal: DirectionAwareSubspacedRoPE | None = (
            DirectionAwareSubspacedRoPE(
                dim=self.topo_dim,
                l_active=self.l_active,
            )
            if self.topo_dim > 0
            else None
        )

    def _head_tau(self, device: torch.device) -> Tensor:
        """返回逐头缩放温度 ``tau_h = min(exp(log_tau_h), ATTN_TAU_MAX)``（``[1, H, 1, 1]``）。"""
        with torch.amp.autocast(device_type=device.type, enabled=False):
            tau = torch.exp(self.log_tau.to(device=device, dtype=torch.float32)).clamp(
                max=ATTN_TAU_MAX
            )
            return tau.view(1, self.heads, 1, 1)

    def _split_field_active_qk_norm(self, x: Tensor, depths: Tensor) -> Tensor:
        """分场活跃子空间无参 QK-RMSNorm（保持 P1 确定性保范与 SO(2) 各向同性）。"""
        # x: [B, H, N, dim_head], depths: [B, N]
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x32 = x.to(dtype=torch.float32)
            if self.phys_dim > 0 and self.topo_dim > 0:
                x_phys = _rms_norm_param_free(x32[..., : self.phys_dim])
                x_topo = self._active_topo_rms_norm(x32[..., self.phys_dim :], depths)
                out = torch.cat((x_phys, x_topo), dim=-1)
            elif self.phys_dim > 0:
                out = _rms_norm_param_free(x32)
            elif self.topo_dim > 0:
                out = self._active_topo_rms_norm(x32, depths)
            else:
                out = _rms_norm_param_free(x32)
        return out.to(dtype=x.dtype)

    def _active_topo_rms_norm(self, x_topo: Tensor, depths: Tensor) -> Tensor:
        """仅对活跃子空间 ``(d == 0) | (l < d)`` 做 RMSNorm 并掩码零化未激活层。"""
        # x_topo: [B, H, N, topo_dim]
        b, h, n, d_t = x_topo.shape
        l_act = self.l_active
        d_s = d_t // l_act
        grouped = x_topo.view(b, h, n, l_act, d_s)

        l_idx = torch.arange(l_act, device=x_topo.device, dtype=torch.long).view(1, 1, l_act)
        d_exp = depths.to(device=x_topo.device, dtype=torch.long).unsqueeze(-1)
        is_cls = d_exp == 0
        active_sub = (is_cls | (l_idx < d_exp)).to(dtype=torch.float32)  # [B, N, l_act]
        active_sub_exp = active_sub.unsqueeze(1).unsqueeze(-1)  # [B, 1, N, l_act, 1]

        masked = grouped * active_sub_exp
        active_elems = (active_sub.sum(dim=-1) * float(d_s)).clamp(min=1.0).unsqueeze(1)
        energy = masked.square().sum(dim=(-2, -1)) / active_elems  # [B, H, N]
        rms_inv = torch.rsqrt(energy + EPS).unsqueeze(-1).unsqueeze(-1)
        return (masked * rms_inv).reshape(b, h, n, d_t)

    def _apply_dual_rope(
        self,
        x: Tensor,
        geom: FractalGeometry,
        topo_cos_sin: tuple[Tensor, Tensor] | None = None,
    ) -> Tensor:
        """对 ``[B, H, N, dim_head]`` 施加物理 2D RoPE 与 8 态 D4 拓扑 RoPE（支持共享 ``cos/sin``）。"""
        if self.rope_cartesian is None and self.rope_fractal is None:
            return x
        if self.rope_cartesian is not None and self.rope_fractal is not None:
            x_phys = self.rope_cartesian.apply_rotation(
                x[..., : self.phys_dim], geom.cos_phi, geom.sin_phi
            )
            if topo_cos_sin is not None:
                x_topo = self.rope_fractal.apply_precomputed(
                    x[..., self.phys_dim :], topo_cos_sin[0], topo_cos_sin[1]
                )
            else:
                x_topo = self.rope_fractal(
                    x[..., self.phys_dim :], geom.q_loc, geom.depths, std_quads=geom.std_quads
                )
            return torch.cat((x_phys, x_topo), dim=-1)
        if self.rope_cartesian is not None:
            return self.rope_cartesian.apply_rotation(x, geom.cos_phi, geom.sin_phi)
        assert self.rope_fractal is not None
        if topo_cos_sin is not None:
            return self.rope_fractal.apply_precomputed(x, topo_cos_sin[0], topo_cos_sin[1])
        return self.rope_fractal(x, geom.q_loc, geom.depths, std_quads=geom.std_quads)

    def _prepare_qk(
        self,
        u: Tensor,
        geom: FractalGeometry,
        *,
        query_only: bool = False,
        key_only: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        """共享私有 QK 制备核（供 ``forward`` 与 ``probe_child_weights`` 同源复用）。

        - ``query_only=True`` 时仅计算并返回已归一化与 RoPE 旋转的 ``q``；
        - ``key_only=True`` 时仅计算并返回已归一化与 RoPE 旋转的 ``k``；
        - 全量 QKV 分支内 ``Q`` 与 ``K`` 共享单次拓扑 ``(cos_t, sin_t)`` 计算。
        """
        bsz, length, _ = u.shape
        if query_only:
            w_q = self.qkv.weight[: self.inner_dim]
            q = F.linear(u, w_q).reshape(bsz, length, self.heads, self.dim_head).transpose(1, 2)
            q = self._split_field_active_qk_norm(q, geom.depths)
            return self._apply_dual_rope(q, geom)
        if key_only:
            w_k = self.qkv.weight[self.inner_dim : 2 * self.inner_dim]
            k = F.linear(u, w_k).reshape(bsz, length, self.heads, self.dim_head).transpose(1, 2)
            k = self._split_field_active_qk_norm(k, geom.depths)
            return self._apply_dual_rope(k, geom)

        qkv = self.qkv(u).reshape(bsz, length, 3, self.heads, self.dim_head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).contiguous().unbind(0)
        q = self._split_field_active_qk_norm(q, geom.depths)
        k = self._split_field_active_qk_norm(k, geom.depths)
        topo_cs = (
            self.rope_fractal.precompute_cos_sin(
                geom.q_loc, geom.depths, std_quads=geom.std_quads
            )
            if self.rope_fractal is not None
            else None
        )
        q = self._apply_dual_rope(q, geom, topo_cos_sin=topo_cs)
        k = self._apply_dual_rope(k, geom, topo_cos_sin=topo_cs)
        return q, k, v

    def _build_measure_bias(
        self,
        depths: Tensor,
        device: torch.device,
        measure_beta: Tensor | None = None,
    ) -> Tensor | None:
        """构建 ``-μ_eff · d_j · ln 4``（``μ_eff = β·(1+Δμ_h)``）及规范 CLS 面积锚定 ``[B, H, 1, S]``。"""
        if self.delta_mu_h is None or self.b_cls_h is None:
            return None
        with torch.amp.autocast(device_type=device.type, enabled=False):
            d_long = depths.to(device=device, dtype=torch.long)
            is_patch = d_long >= 1
            is_cls = d_long == 0
            log4 = math.log(4.0)
            beta = (
                torch.tensor(1.0, device=device, dtype=torch.float32)
                if measure_beta is None
                else measure_beta.to(device=device, dtype=torch.float32)
            )
            mu = (
                beta * (1.0 + self.delta_mu_h.to(device=device, dtype=torch.float32))
            ).view(1, self.heads, 1)
            b_cls = self.b_cls_h.to(device=device, dtype=torch.float32).view(1, self.heads, 1)

            patch_term = -mu * (d_long.clamp(min=0).to(torch.float32) * log4).unsqueeze(1)
            # 规范 CLS 面积锚定: -μ_eff * (d_ref * ln 4 - ln R_0) + b_cls_h
            d_ref = float(max(0, self.cand_max_capacity - 1))
            area = torch.where(
                is_patch,
                torch.exp2(-2.0 * d_long.clamp(min=1).to(torch.float32)),
                torch.zeros_like(d_long, dtype=torch.float32),
            )
            r0 = area.sum(dim=-1, keepdim=True).clamp(min=EPS)  # [B, 1]
            cls_anchor = -mu * (d_ref * log4 - torch.log(r0)).unsqueeze(1) + b_cls

            bias = torch.where(is_patch.unsqueeze(1), patch_term, torch.zeros_like(patch_term))
            bias = torch.where(is_cls.unsqueeze(1), cls_anchor, bias)
            return bias.unsqueeze(2)  # [B, H, 1, S]

    def _build_additive_bias(
        self,
        geom: FractalGeometry,
        attention_mask: Tensor | None,
        tree_dist: Tensor | None,
        q: Tensor,
        measure_beta: Tensor | None = None,
    ) -> Tensor | None:
        additive: Tensor | None = None
        if self.alpha_h is not None:
            dist = tree_dist if tree_dist is not None else tree_geodesic_distance(geom)
            slope = F.softplus(self.alpha_h.to(device=q.device, dtype=torch.float32)).view(
                1, self.heads, 1, 1
            )
            additive = (-slope * dist.to(device=q.device, dtype=torch.float32)).to(dtype=q.dtype)

        m_bias = self._build_measure_bias(geom.depths, q.device, measure_beta=measure_beta)
        if m_bias is not None:
            m_cast = m_bias.to(dtype=q.dtype)
            additive = m_cast if additive is None else additive + m_cast

        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                fill = torch.zeros(attention_mask.shape, device=q.device, dtype=q.dtype)
                mask_add = fill.masked_fill(~attention_mask, ATTENTION_MASK_FILL)
            else:
                mask_add = attention_mask.to(device=q.device, dtype=q.dtype)
            additive = mask_add if additive is None else additive + mask_add
        return additive

    def forward(
        self,
        x: Tensor,
        geom: FractalGeometry,
        attention_mask: Tensor | None = None,
        tree_dist: Tensor | None = None,
        measure_beta: Tensor | None = None,
    ) -> Tensor:
        bsz, length, _ = x.shape
        q, k, v = self._prepare_qk(x, geom, query_only=False)
        tau = self._head_tau(q.device).to(dtype=q.dtype)
        q = q * tau
        additive = self._build_additive_bias(
            geom, attention_mask, tree_dist, q, measure_beta=measure_beta
        )
        mixed = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=additive,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=False,
            scale=self.scale,
        )
        hidden = mixed.transpose(1, 2).contiguous().reshape(bsz, length, self.inner_dim)
        return self.proj_dropout(self.proj(hidden))


__all__ = [
    "ManifoldNativeAttention",
    "attention_mask_from_depths",
]
