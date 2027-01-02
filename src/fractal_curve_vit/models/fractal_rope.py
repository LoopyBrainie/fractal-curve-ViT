"""Stage 4: ``Cartesian2DRoPE`` 与 8 态完备 ``D_4`` ``DirectionAwareSubspacedRoPE``。

- ``Cartesian2DRoPE``：固定 ``grid_scale = float(1 << cand_max_capacity)`` 与
  ``theta = ROPE_CARTESIAN_THETA (100.0)``，FP32 纯 ``(cos, sin)`` 复对旋转。
- ``DirectionAwareSubspacedRoPE``：8 态完备 ``D_4`` LUT（``d4_next_table``, ``d4_geom_table``）、
  零均值对称格雷码基角 ``{-3π/4, -π/4, +π/4, +3π/4}``、乘性频率微调 ``(1 + Δω_{l,k})``
  （暴露 ``no_weight_decay_params()``）与 FP32 纯 ``(cos, sin)`` 复对旋转。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

from fractal_curve_vit.core.constants import (
    ROPE_BASE,
    ROPE_CARTESIAN_THETA,
    ROPE_MACRO_BASE,
    ROPE_MACRO_RATIO,
    HilbertTopologyLUT,
)
from fractal_curve_vit.core.contract import validate_c4_divisibility


def _rotate_pairs_fp32(
    values: Tensor,
    cos_phi: Tensor,
    sin_phi: Tensor,
) -> Tensor:
    """在 FP32 下对 ``[B, H, N, D]`` 执行纯 ``(cos, sin)`` 复对旋转。"""
    # values: [B, H, N, D]; cos_phi / sin_phi: [B, N, D//2] 或 [N, D//2]
    cos = cos_phi
    sin = sin_phi
    if cos.ndim == 2:
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.ndim == 3:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    pairs = values.reshape(*values.shape[:-1], values.shape[-1] // 2, 2)
    x0 = pairs[..., 0]
    x1 = pairs[..., 1]
    out0 = cos * x0 - sin * x1
    out1 = sin * x0 + cos * x1
    return torch.stack((out0, out1), dim=-1).reshape_as(values)


class Cartesian2DRoPE(nn.Module):
    """2D Axial 物理坐标旋转位置编码（固定 ``theta = ROPE_CARTESIAN_THETA = 100.0``）。"""

    def __init__(self, dim: int, theta: float = ROPE_CARTESIAN_THETA) -> None:
        super().__init__()
        if dim < 4 or dim % 4 != 0:
            raise ValueError(f"dim must be a positive multiple of 4 for 2D Axial RoPE, got {dim}")
        self.dim = dim
        self.theta = float(theta)
        index = torch.arange(dim // 4, dtype=torch.float32)
        self.register_buffer("freqs", self.theta ** (-4.0 * index / dim), persistent=False)

    def precompute(
        self,
        coords: Tensor,
        depths: Tensor | None = None,
        grid_scale: float = 16.0,
    ) -> tuple[Tensor, Tensor]:
        """预计算 ``(cos_phi, sin_phi)``，形状各为 ``[..., dim // 2]``（FP32）。"""
        with torch.amp.autocast(device_type=coords.device.type, enabled=False):
            pos = (coords.to(dtype=torch.float32) - 0.5) * float(grid_scale)
            freqs = self.freqs.to(device=coords.device, dtype=torch.float32)
            phi_x = pos[..., 0:1] * freqs
            phi_y = pos[..., 1:2] * freqs
            phi = torch.cat((phi_x, phi_y), dim=-1)
            if depths is not None:
                active = (depths > 0).to(dtype=torch.float32).unsqueeze(-1)
                phi = phi * active
            return torch.cos(phi), torch.sin(phi)

    def forward(
        self,
        coords: Tensor,
        depths: Tensor | None = None,
        grid_scale: float = 16.0,
    ) -> tuple[Tensor, Tensor]:
        return self.precompute(coords, depths=depths, grid_scale=grid_scale)

    def apply_rotation(
        self,
        values: Tensor,
        cos_phi: Tensor,
        sin_phi: Tensor,
    ) -> Tensor:
        """在 FP32 岛内执行纯 ``(cos, sin)`` 复对旋转后回原 dtype。"""
        with torch.amp.autocast(device_type=values.device.type, enabled=False):
            out = _rotate_pairs_fp32(
                values.to(dtype=torch.float32),
                cos_phi.to(device=values.device, dtype=torch.float32),
                sin_phi.to(device=values.device, dtype=torch.float32),
            )
        return out.to(dtype=values.dtype)


class DirectionAwareSubspacedRoPE(nn.Module):
    """8 态完备 ``D_4`` 子空间隔离拓扑 RoPE（零均值基角 + 乘性频率微调 ``Δω``）。"""

    def __init__(
        self,
        dim: int,
        l_active: int,
        initial_dir: int = 0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.l_active = l_active
        self.initial_dir = initial_dir
        self.dim_per_subspace = validate_c4_divisibility(
            dim, l_active, context="DirectionAwareSubspacedRoPE"
        )
        self.num_freqs = self.dim_per_subspace // 2

        self.lut = HilbertTopologyLUT()

        # 零均值对称格雷码基角: {-3π/4, -π/4, +π/4, +3π/4}
        self.register_buffer(
            "base_angles",
            torch.tensor([-0.75, -0.25, 0.25, 0.75], dtype=torch.float32) * math.pi,
            persistent=False,
        )

        # 分段频率展宽（macro + micro）
        macro_freqs = int(self.num_freqs * ROPE_MACRO_RATIO)
        k_idx = torch.arange(self.num_freqs, dtype=torch.float32)
        macro_inv = torch.pow(ROPE_MACRO_BASE, -2.0 * k_idx[:macro_freqs] / dim)
        micro_inv = torch.pow(ROPE_BASE, -2.0 * k_idx[macro_freqs:] / dim)
        self.register_buffer("inv_freq", torch.cat((macro_inv, micro_inv), dim=0), persistent=False)

        # 乘性频率微调 Δω ∈ R^{l_active × K_f}（零初始化，严格保持跨深度 P2 抵消）
        self.delta_omega = nn.Parameter(
            torch.zeros(l_active, self.num_freqs, dtype=torch.float32)
        )

    def no_weight_decay_params(self) -> list[nn.Parameter]:
        """暴露给 ``build_param_groups`` 的裸高维 ``no_decay`` 参数。"""
        return [self.delta_omega]

    def _compute_d4_states_and_geom(self, q_loc: Tensor) -> tuple[Tensor, Tensor]:
        """按 8 态 ``D_4`` 状态机递推局部方向态与几何映射象限。"""
        prefix_shape = q_loc.shape[:-1]
        l_len = q_loc.shape[-1]
        state = torch.full(prefix_shape, self.initial_dir, dtype=torch.long, device=q_loc.device)
        next_lut = self.lut.d4_next_table
        geom_lut = self.lut.d4_geom_table
        state_list: list[Tensor] = []
        geom_list: list[Tensor] = []
        for level in range(l_len):
            q_l = q_loc[..., level].clamp(0, 3)
            state_list.append(state)
            geom_list.append(geom_lut[state, q_l])
            state = next_lut[state, q_l]
        return torch.stack(state_list, dim=-1), torch.stack(geom_list, dim=-1)

    def precompute_cos_sin(
        self,
        q_loc: Tensor,
        depths: Tensor,
        std_quads: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """在 FP32 下计算 ``(cos, sin)``，形状 ``[..., dim // 2]``。

        若传入静态预计算的 ``std_quads``，直接跳过 ``L`` 步 D4 状态机递推。
        """
        with torch.amp.autocast(device_type=q_loc.device.type, enabled=False):
            if std_quads is None:
                _, quads = self._compute_d4_states_and_geom(q_loc[..., : self.l_active])
            else:
                quads = std_quads[..., : self.l_active].to(device=q_loc.device, dtype=torch.long)
            base_theta = self.base_angles.to(device=q_loc.device, dtype=torch.float32)[quads]
            freq_mod = self.inv_freq.to(device=q_loc.device, dtype=torch.float32).unsqueeze(0) * (
                1.0 + self.delta_omega.to(device=q_loc.device, dtype=torch.float32)
            )  # [l_active, num_freqs]
            theta = base_theta.unsqueeze(-1) * freq_mod  # [..., l_active, num_freqs]

            l_idx = torch.arange(self.l_active, device=q_loc.device, dtype=torch.long)
            depth_mask = (l_idx < depths.unsqueeze(-1)).to(dtype=torch.float32).unsqueeze(-1)
            theta = theta * depth_mask
            cos_t = torch.cos(theta).reshape(*q_loc.shape[:-1], self.dim // 2)
            sin_t = torch.sin(theta).reshape(*q_loc.shape[:-1], self.dim // 2)
            return cos_t, sin_t

    def apply_precomputed(
        self,
        x: Tensor,
        cos_t: Tensor,
        sin_t: Tensor,
    ) -> Tensor:
        """在 FP32 岛内复用预计算 ``(cos_t, sin_t)`` 对 ``x`` 执行复对旋转后回原 dtype。"""
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            out = _rotate_pairs_fp32(
                x.to(dtype=torch.float32),
                cos_t.to(device=x.device, dtype=torch.float32),
                sin_t.to(device=x.device, dtype=torch.float32),
            )
        return out.to(dtype=x.dtype)

    def apply_rotation(
        self,
        x: Tensor,
        q_loc: Tensor,
        depths: Tensor,
        std_quads: Tensor | None = None,
    ) -> Tensor:
        """``x: [B, H, N, dim]``, ``q_loc: [B, N, l_active]``, ``depths: [B, N]``。"""
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            cos_t, sin_t = self.precompute_cos_sin(q_loc, depths, std_quads=std_quads)
            out = _rotate_pairs_fp32(x.to(dtype=torch.float32), cos_t, sin_t)
        return out.to(dtype=x.dtype)

    def forward(
        self,
        x: Tensor,
        q_loc: Tensor,
        depths: Tensor,
        std_quads: Tensor | None = None,
    ) -> Tensor:
        return self.apply_rotation(x, q_loc, depths, std_quads=std_quads)


__all__ = [
    "Cartesian2DRoPE",
    "DirectionAwareSubspacedRoPE",
]
