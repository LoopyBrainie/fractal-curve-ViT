"""流形注意力。

文档数据流::

    q, k, v = split(QKV(x))
    物理场 = 前 1/4 头维，Cartesian2DRoPE(coords(paths, depths))
    拓扑场 = 后 3/4 头维，DirectionAwareSubspacedRoPE
    scores = (q k^T) / sqrt(d_head)
    out = proj(softmax(mask(scores)) v)

布尔屏蔽位置是 -1e4。坐标在 RoPE 之前由路径还原，不读取尚未生成的 coords。
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from fractal_curve_vit.models.fractal_path import coords_from_paths
from fractal_curve_vit.models.fractal_rope import Cartesian2DRoPE, DirectionAwareSubspacedRoPE

RopeMode = Literal["dual", "axial_2d", "fractal", "none"]
ATTENTION_MASK_FILL = -1e4


def attention_mask_from_depths(depths: torch.Tensor) -> torch.Tensor:
    """``[B, S]`` 深度变成 ``[B, 1, 1, S]`` 布尔掩码。True 表示可以关注。

    槽位 0 是 CLS，始终有效。其余位置 ``depth < 0`` 是 padding。
    """
    if depths.ndim != 2:
        raise ValueError(f"depths must be [B, S], got {tuple(depths.shape)}")
    valid = depths >= 0
    valid = valid.clone()
    if valid.shape[1] > 0:
        valid[:, 0] = True
    return valid[:, None, None, :]


def apply_attention_mask(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """把文档规定的掩码加到注意力分数上。"""
    if mask.dtype == torch.bool:
        return scores.masked_fill(~mask, ATTENTION_MASK_FILL)
    return scores + mask


class ManifoldNativeAttention(nn.Module):
    """支持 ``dual | axial_2d | fractal | none`` 消融与 Value 流 STE 门的 SDPA 注意力。"""

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int = 64,
        max_level: int = 8,
        dropout: float = 0.0,
        macro_ratio: float = 0.5,
        macro_base: float = 1000.0,
        rope_mode: RopeMode = "dual",
        phys_ratio: float = 0.25,
        use_value_ste_gate: bool = False,
    ) -> None:
        super().__init__()
        if heads < 1:
            raise ValueError(f"heads must be positive, got {heads}")
        if rope_mode not in {"dual", "axial_2d", "fractal", "none"}:
            raise ValueError(
                f"rope_mode must be 'dual', 'axial_2d', 'fractal' or 'none', got {rope_mode!r}"
            )
        if not (0.0 <= phys_ratio <= 1.0):
            raise ValueError(f"phys_ratio must be in [0, 1], got {phys_ratio}")

        if rope_mode == "none":
            phys_dim, topo_dim = 0, 0
        elif rope_mode == "axial_2d":
            phys_dim, topo_dim = dim_head, 0
            if phys_dim < 4 or phys_dim % 4 != 0:
                raise ValueError(
                    f"axial_2d requires dim_head to be a positive multiple of 4, got {dim_head}"
                )
        elif rope_mode == "fractal":
            # 保留 dim_topo 划分并将 dim_phys 切片恒等透传，避免推荐基线违反 C4 整除
            phys_dim = int(round(dim_head * phys_ratio))
            topo_dim = dim_head - phys_dim
            if max_level < 1 or topo_dim < 2 * max_level or topo_dim % (2 * max_level) != 0:
                raise ValueError(
                    f"topological field {topo_dim} cannot be split into {max_level} even subspaces"
                )
        else:  # dual
            phys_dim = int(round(dim_head * phys_ratio))
            topo_dim = dim_head - phys_dim
            if phys_dim < 4 or phys_dim % 4 != 0:
                raise ValueError(
                    f"physical field dim must be a positive multiple of 4, got {phys_dim}"
                )
            if max_level < 1 or topo_dim < 2 * max_level or topo_dim % (2 * max_level) != 0:
                raise ValueError(
                    f"topological field {topo_dim} cannot be split into {max_level} even subspaces"
                )

        self.dim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.max_level = max_level
        self.rope_mode: RopeMode = rope_mode
        self.phys_ratio = phys_ratio
        self.phys_dim = phys_dim
        self.topo_dim = topo_dim
        self.use_value_ste_gate = use_value_ste_gate
        self.inner_dim = heads * dim_head
        self.scale = dim_head ** -0.5
        self.qkv = nn.Linear(dim, self.inner_dim * 3, bias=True)
        self.proj = nn.Linear(self.inner_dim, dim, bias=True)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj_dropout = nn.Dropout(dropout)
        self.rope_cartesian: Cartesian2DRoPE | None = (
            Cartesian2DRoPE(dim=phys_dim, theta=macro_base)
            if rope_mode in {"dual", "axial_2d"}
            else None
        )
        self.rope_fractal: DirectionAwareSubspacedRoPE | None = (
            DirectionAwareSubspacedRoPE(
                dim=topo_dim,
                max_level=max_level,
                macro_ratio=macro_ratio,
                macro_base=macro_base,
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
        """把布尔屏蔽和浮点偏置合成 SDPA 的加性掩码。布尔位置仍是 -1e4。"""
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
        if levels_info is not None and (self.rope_cartesian is not None or self.rope_fractal is not None):
            paths = levels_info.paths
            depths = levels_info.depths
            if paths.shape[-2] != length or depths.shape[-1] != length:
                raise ValueError(
                    f"levels_info length must match tokens {length}, "
                    f"got paths {tuple(paths.shape)} and depths {tuple(depths.shape)}"
                )
            if paths.shape[-1] != self.max_level:
                raise ValueError(
                    f"path length must equal max_level {self.max_level}, got {paths.shape[-1]}"
                )
            phys = self.phys_dim
            if self.rope_cartesian is not None and self.rope_fractal is not None:
                q_phys, k_phys = q[..., :phys], k[..., :phys]
                q_topo, k_topo = q[..., phys:], k[..., phys:]
                coords = coords_from_paths(paths, depths, self.max_level, center=True)
                cos_phi, sin_phi = self.rope_cartesian(
                    coords, depths=depths, grid_scale=float(1 << self.max_level)
                )
                q_phys, k_phys = self.rope_cartesian.apply_rotation(q_phys, k_phys, cos_phi, sin_phi)
                q_topo = self.rope_fractal(q_topo, levels_info)
                k_topo = self.rope_fractal(k_topo, levels_info)
                q = torch.cat((q_phys, q_topo), dim=-1)
                k = torch.cat((k_phys, k_topo), dim=-1)
            elif self.rope_cartesian is not None:
                coords = coords_from_paths(paths, depths, self.max_level, center=True)
                cos_phi, sin_phi = self.rope_cartesian(
                    coords, depths=depths, grid_scale=float(1 << self.max_level)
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
    "ATTENTION_MASK_FILL",
    "ManifoldNativeAttention",
    "RopeMode",
    "apply_attention_mask",
    "attention_mask_from_depths",
]
