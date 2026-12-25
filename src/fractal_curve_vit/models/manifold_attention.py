"""流形注意力。

物理场（前 ``phys_dim``）使用 ``Cartesian2DRoPE``（固定参考尺度 ``rope_grid_scale = 2^L_cap``）；
拓扑场（后 ``topo_dim``）使用 ``DirectionAwareSubspacedRoPE``（静态容量 ``level_capacity``）。
布尔屏蔽位置填 ``ATTENTION_MASK_FILL``（源自 ``core/constants.py``）。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from fractal_curve_vit.core.constants import ATTENTION_MASK_FILL, ROPE_MACRO_BASE
from fractal_curve_vit.core.contract import RopeMode, StaticModelSpec
from fractal_curve_vit.models.fractal_path import coords_from_paths
from fractal_curve_vit.models.fractal_rope import Cartesian2DRoPE, DirectionAwareSubspacedRoPE


def attention_mask_from_depths(depths: torch.Tensor) -> torch.Tensor:
    """``[B, S]`` 深度变成 ``[B, 1, 1, S]`` 布尔掩码。True 表示可以关注。"""
    if depths.ndim != 2:
        raise ValueError(f"depths must be [B, S], got {tuple(depths.shape)}")
    valid = depths >= 0
    valid = valid.clone()
    if valid.shape[1] > 0:
        valid[:, 0] = True
    return valid[:, None, None, :]


def apply_attention_mask(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """把规定的掩码加到注意力分数上。"""
    if mask.dtype == torch.bool:
        return scores.masked_fill(~mask, ATTENTION_MASK_FILL)
    return scores + mask


class ManifoldNativeAttention(nn.Module):
    """支持 ``dual | axial_2d | fractal | none`` 与 Value 流 STE 门的 SDPA 注意力。"""

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        static_spec: StaticModelSpec,
        *,
        dropout: float = 0.0,
        rope_mode: RopeMode = "dual",
        use_value_ste_gate: bool = False,
    ) -> None:
        super().__init__()
        if heads < 1:
            raise ValueError(f"heads must be positive, got {heads}")
        if rope_mode not in {"dual", "axial_2d", "fractal", "none"}:
            raise ValueError(
                f"rope_mode must be 'dual', 'axial_2d', 'fractal' or 'none', got {rope_mode!r}"
            )

        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.level_capacity = static_spec.level_capacity
        self.rope_mode: RopeMode = rope_mode
        self.phys_dim = static_spec.phys_dim
        self.topo_dim = static_spec.topo_dim
        self.rope_grid_scale = static_spec.rope_grid_scale
        self.use_value_ste_gate = use_value_ste_gate
        self.inner_dim = heads * dim_head
        self.scale = dim_head ** -0.5
        self.qkv = nn.Linear(dim, self.inner_dim * 3, bias=True)
        self.proj = nn.Linear(self.inner_dim, dim, bias=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
        self.rope_cartesian: Cartesian2DRoPE | None = (
            Cartesian2DRoPE(dim=self.phys_dim, theta=ROPE_MACRO_BASE)
            if rope_mode in {"dual", "axial_2d"}
            else None
        )
        self.rope_fractal: DirectionAwareSubspacedRoPE | None = (
            DirectionAwareSubspacedRoPE(
                dim=self.topo_dim,
                level_capacity=self.level_capacity,
            )
            if rope_mode in {"dual", "fractal"}
            else None
        )

    def _additive_mask(
        self,
        length: int,
        lca_bias: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        query: torch.Tensor,
    ) -> torch.Tensor | None:
        """把布尔屏蔽和浮点偏置合成 SDPA 的加性掩码。"""
        additive = None
        if lca_bias is not None:
            additive = lca_bias.to(device=query.device, dtype=query.dtype)
        if attention_mask is None:
            return additive
        if attention_mask.dtype == torch.bool:
            fill = torch.zeros(
                attention_mask.shape,
                device=query.device,
                dtype=query.dtype,
            )
            attention_mask = fill.masked_fill(~attention_mask, ATTENTION_MASK_FILL)
        else:
            attention_mask = attention_mask.to(device=query.device, dtype=query.dtype)
        return attention_mask if additive is None else additive + attention_mask

    def forward(
        self,
        x: torch.Tensor,
        levels_info: object | None = None,
        attention_mask: torch.Tensor | None = None,
        lca_bias: torch.Tensor | None = None,
        value_ste_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, length, _ = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.heads, self.dim_head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).contiguous().unbind(0)
        if levels_info is not None and (
            self.rope_cartesian is not None or self.rope_fractal is not None
        ):
            paths = levels_info.paths
            depths = levels_info.depths
            if paths.shape[-2] != length or depths.shape[-1] != length:
                raise ValueError(
                    f"levels_info length must match tokens {length}, "
                    f"got paths {tuple(paths.shape)} and depths {tuple(depths.shape)}"
                )
            if paths.shape[-1] != self.level_capacity:
                raise ValueError(
                    f"path length must equal level_capacity {self.level_capacity}, "
                    f"got {paths.shape[-1]}"
                )
            phys = self.phys_dim
            if self.rope_cartesian is not None and self.rope_fractal is not None:
                q_phys, k_phys = q[..., :phys], k[..., :phys]
                q_topo, k_topo = q[..., phys:], k[..., phys:]
                coords = coords_from_paths(paths, depths, self.level_capacity, center=True)
                cos_phi, sin_phi = self.rope_cartesian(
                    coords, depths=depths, grid_scale=self.rope_grid_scale
                )
                q_phys, k_phys = self.rope_cartesian.apply_rotation(q_phys, k_phys, cos_phi, sin_phi)
                q_topo = self.rope_fractal(q_topo, levels_info)
                k_topo = self.rope_fractal(k_topo, levels_info)
                q = torch.cat((q_phys, q_topo), dim=-1)
                k = torch.cat((k_phys, k_topo), dim=-1)
            elif self.rope_cartesian is not None:
                coords = coords_from_paths(paths, depths, self.level_capacity, center=True)
                cos_phi, sin_phi = self.rope_cartesian(
                    coords, depths=depths, grid_scale=self.rope_grid_scale
                )
                q, k = self.rope_cartesian.apply_rotation(q, k, cos_phi, sin_phi)
            elif self.rope_fractal is not None:
                q_topo = self.rope_fractal(q[..., phys:], levels_info)
                k_topo = self.rope_fractal(k[..., phys:], levels_info)
                if phys > 0:
                    q = torch.cat((q[..., :phys], q_topo), dim=-1)
                    k = torch.cat((k[..., :phys], k_topo), dim=-1)
                else:
                    q, k = q_topo, k_topo

        if value_ste_gate is not None and length > 1:
            gate = value_ste_gate[:, None, :, None].to(dtype=v.dtype)
            v = torch.cat((v[:, :, :1, :], v[:, :, 1:, :] * gate), dim=2)

        additive = self._additive_mask(length, lca_bias, attention_mask, q)
        mixed = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=additive,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
            is_causal=False,
            scale=self.scale,
        )
        hidden = mixed.transpose(1, 2).contiguous().reshape(batch, length, self.inner_dim)
        return self.proj_dropout(self.proj(hidden))


__all__ = [
    "ManifoldNativeAttention",
    "RopeMode",
    "apply_attention_mask",
    "attention_mask_from_depths",
]
