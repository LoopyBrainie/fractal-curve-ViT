"""V2 DirectionAwareSubspacedRoPE — 测试用 oracle(重构前实现)。

数学契约与 V3 完全一致,仅 forward 路径保留**重构前**的反模式:
- `_compute_dirs` 使用 `for level in range(1, L)` Python 循环
- `_build_rotations` 使用 `torch.zeros` + scatter(而非 `torch.stack`)
- `forward` 使用 `for level × for k` 双重 Python 循环(而非单次 einsum)

不得用于 src/ 路径;仅 tests/math_invariance/ 内部作为 V3 比较的对照 oracle。
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Tuple

import torch
import torch.nn as nn

from fractal_curve_vit.core.constants import HilbertTopologyLUT

if TYPE_CHECKING:
    from fractal_curve_vit.core.levels_info import LevelsInfo


class DirectionAwareSubspacedRoPE_V2(nn.Module):
    """V2 baseline:方向感知子空间隔离 RoPE(双重 Python 循环版)。"""

    def __init__(
        self,
        dim: int,
        max_level: int = 8,
        base: float = 10000.0,
        initial_dir: int = 0,
        macro_ratio: float = 0.5,
        macro_base: float = 1000.0,
    ) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"dim must be even, got {dim}")

        self.dim = dim
        self.max_level = max_level
        self.base = base
        self.initial_dir = initial_dir
        self.macro_ratio = macro_ratio
        self.macro_base = macro_base

        self.dim_per_subspace = dim // max_level
        if self.dim_per_subspace % 2 != 0:
            raise ValueError(
                f"dim_per_subspace ({self.dim_per_subspace}) must be even. "
                f"Consider using dim divisible by 2 * max_level."
            )

        # 与 V3 共享同一 HilbertTopologyLUT(数据必须一致)
        self.lut = HilbertTopologyLUT()

        # base_angles 与 V3 完全一致
        self.register_buffer(
            "base_angles",
            torch.tensor([0.0, 0.5, 1.5, 1.0]) * math.pi,
            persistent=False,
        )

        # inv_freq 与 V3 完全一致
        num_freqs = self.dim_per_subspace // 2
        macro_freqs = int(num_freqs * macro_ratio)
        micro_freqs = num_freqs - macro_freqs
        k_indices = torch.arange(num_freqs, dtype=torch.float32)
        macro_inv_freq = torch.pow(macro_base, -2.0 * k_indices[:macro_freqs] / dim)
        micro_inv_freq = torch.pow(base, -2.0 * k_indices[macro_freqs:] / dim)
        inv_freq = torch.cat([macro_inv_freq, micro_inv_freq], dim=0)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # delta_theta 与 V3 完全一致(初始化 1e-4)
        self.delta_theta = nn.Parameter(torch.full((max_level + 1, num_freqs), 1e-4))

    def _compute_dirs(self, paths: torch.Tensor) -> torch.Tensor:
        """V2 反模式:显式 Python 循环计算方向状态轨迹。

        等价公式:
            d_0 = initial_dir
            d_l = NEXT_DIR_TABLE[d_{l-1}, q_{l-1}]  for l >= 1
        """
        B, N, L = paths.shape
        device = paths.device

        dirs = torch.zeros(B, N, L, dtype=torch.long, device=device)
        dirs[..., 0] = self.initial_dir

        # V2 反模式:对 L-1 层显式 Python 迭代
        for level in range(1, L):
            prev_dirs = dirs[:, :, level - 1]
            prev_quads = paths[:, :, level - 1]
            dirs[:, :, level] = self.lut.next_dir_table[prev_dirs, prev_quads]

        return dirs

    def _build_rotations(
        self,
        std_quads: torch.Tensor,
        depths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """V2 反模式:torch.zeros + scatter 构造旋转矩阵(而非 torch.stack)。

        返回 (rotations, theta) — rotations 形状 [B, N, L, K, 2, 2]
        """
        B, N, L = std_quads.shape
        D_s = self.dim_per_subspace
        num_freqs = D_s // 2
        device = std_quads.device

        base_theta = self.base_angles[std_quads]
        theta = base_theta.unsqueeze(-1) * self.inv_freq.view(1, 1, 1, num_freqs)

        depths_clamped = depths.clamp(0, self.max_level)
        delta = self.delta_theta[depths_clamped]
        theta = theta + delta.unsqueeze(2)

        level_indices = torch.arange(L, device=device).view(1, 1, L, 1)
        depth_mask = (level_indices < depths.unsqueeze(-1).unsqueeze(-1)).float()
        theta = theta * depth_mask

        cos_theta = torch.cos(theta)
        sin_theta = torch.sin(theta)

        # V2 反模式:torch.zeros + 4 次 scatter 赋值
        rotations = torch.zeros(
            B, N, L, num_freqs, 2, 2,
            dtype=torch.float32,
            device=device,
        )
        rotations[..., 0, 0] = cos_theta
        rotations[..., 0, 1] = -sin_theta
        rotations[..., 1, 0] = sin_theta
        rotations[..., 1, 1] = cos_theta

        return rotations, theta

    def forward(
        self,
        x: torch.Tensor,
        levels_info: "LevelsInfo",
    ) -> torch.Tensor:
        """V2 forward:双向 Python 循环(测试对比 oracle)。"""
        B, H, N, D = x.shape
        L = self.max_level
        D_s = D // L

        if D_s * L != D:
            raise ValueError(
                f"D={D} must be divisible by L={L}. Got D_s={D_s} which gives {D_s * L} != D."
            )

        paths = levels_info.paths
        depths = levels_info.depths.clamp(0, L).long()

        dirs = self._compute_dirs(paths)
        std_quads = self.lut.geom_map_table[dirs, paths]
        rotations, _ = self._build_rotations(std_quads, depths)
        # BF16 兼容:rotations 是 FP32 buffer,需 cast 到 x.dtype
        rotations = rotations.to(x.dtype)

        x_sub = x.view(B, H, N, L, D_s)
        x_rot = torch.zeros_like(x_sub)

        # V2 的双重 Python 循环(反模式),但保留标准旋转矩阵语义
        # (即 V2 原始代码中的 `rot_l[:, :, k].transpose(-2, -1)` + einsum
        #  实际上等价于 R^T @ x — V2 历史 bug;此处保留 R @ x 标准方向,
        #  以保证 V2/V3 数值等价;Python 循环本身是 V3 向量化重构的真正目标)
        for level in range(L):
            rot_l = rotations[:, :, level]
            for k in range(D_s // 2):
                x_pair = x_sub[..., level, 2 * k : 2 * k + 2]
                x_rot[..., level, 2 * k : 2 * k + 2] = torch.einsum(
                    "bnij,bhnj->bhni", rot_l[:, :, k], x_pair
                )

        return x_rot.view(B, H, N, D)


__all__ = ["DirectionAwareSubspacedRoPE_V2"]