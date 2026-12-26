"""分辨率无关的四叉树候选网格与轻量区域打分头。

- ``QuadtreeCandidateGrid``：构造期按 PyTorch ``(gy, gx)`` 行主序预计算并注册
  归一化 ``[0, 1]`` 静态非持久化 buffer。
- ``extract_candidate_features``：对 ``SharedConv`` 特征固定跑满静态多尺度池化
  ``min_level..max_capacity``（无越界抛错，保证跨分辨率计算图拓扑一致）。
- ``RegionScorer``：``LayerNorm → Linear(bias=False) + active depth_bias``。
- ``UniformGridGenerator``：2 幂精确均匀网格基线。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from fractal_curve_vit.core.constants import (
    CAND_MAX_LEVEL_LIMIT,
    CAND_MIN_LEVEL_DEFAULT,
    MAX_LEVEL_CAPACITY,
)
from fractal_curve_vit.core.curve_hilbert import HilbertCurve
from fractal_curve_vit.models.fractal_path import quadrant_paths


class QuadtreeCandidateGrid(nn.Module):
    """按 ``(gy, gx)`` 行主序预计算的静态归一化四叉树候选池。"""

    def __init__(
        self,
        *,
        min_level: int = CAND_MIN_LEVEL_DEFAULT,
        max_capacity: int = CAND_MAX_LEVEL_LIMIT,
        level_capacity: int = MAX_LEVEL_CAPACITY,
    ) -> None:
        super().__init__()
        if not (0 <= min_level <= max_capacity <= level_capacity):
            raise ValueError(
                f"Expected 0 <= min_level <= max_capacity <= level_capacity, "
                f"got min_level={min_level}, max_capacity={max_capacity}, "
                f"level_capacity={level_capacity}"
            )
        self.min_level = min_level
        self.max_capacity = max_capacity
        self.level_capacity = level_capacity

        grid_max = 1 << level_capacity if level_capacity > 0 else 1
        box_chunks: list[Tensor] = []
        depth_chunks: list[Tensor] = []
        path_chunks: list[Tensor] = []
        dist_chunks: list[Tensor] = []
        parent_chunks: list[Tensor] = []
        child_chunks: list[Tensor] = []

        level_offset: dict[int, int] = {}
        offset = 0
        for level in range(min_level, max_capacity + 1):
            side = 1 << level
            count = side * side
            level_offset[level] = offset

            gy, gx = torch.meshgrid(
                torch.arange(side, dtype=torch.long),
                torch.arange(side, dtype=torch.long),
                indexing="ij",
            )
            gy_f = gy.reshape(-1)
            gx_f = gx.reshape(-1)

            side_f = float(side)
            boxes = torch.stack(
                (
                    gx_f.to(dtype=torch.float32) / side_f,
                    gy_f.to(dtype=torch.float32) / side_f,
                    (gx_f + 1).to(dtype=torch.float32) / side_f,
                    (gy_f + 1).to(dtype=torch.float32) / side_f,
                ),
                dim=-1,
            )
            shift = level_capacity - level
            paths = quadrant_paths(gx_f << shift, gy_f << shift, level_capacity)

            cx_grid = (((gx_f * 2 + 1) * grid_max) // (2 * side)).clamp(0, grid_max - 1)
            cy_grid = (((gy_f * 2 + 1) * grid_max) // (2 * side)).clamp(0, grid_max - 1)
            distances = HilbertCurve.xy_to_d_batch(grid_max, cx_grid, cy_grid)

            box_chunks.append(boxes)
            depth_chunks.append(torch.full((count,), level, dtype=torch.long))
            path_chunks.append(paths)
            dist_chunks.append(distances)

            if level > min_level:
                parent_side = side // 2
                parent_idx = level_offset[level - 1] + (gy_f // 2) * parent_side + (gx_f // 2)
                child_idx = offset + torch.arange(count, dtype=torch.long)
                parent_chunks.append(parent_idx)
                child_chunks.append(child_idx)

            offset += count

        all_distances = torch.cat(dist_chunks, dim=0)
        hilbert_order = torch.argsort(all_distances, dim=0, stable=True)

        self.num_candidates = offset
        self.register_buffer("norm_boxes", torch.cat(box_chunks, dim=0), persistent=False)
        self.register_buffer("depths", torch.cat(depth_chunks, dim=0), persistent=False)
        self.register_buffer("paths", torch.cat(path_chunks, dim=0), persistent=False)
        self.register_buffer("hilbert_order", hilbert_order, persistent=False)
        if parent_chunks:
            self.register_buffer("parent_idx", torch.cat(parent_chunks, dim=0), persistent=False)
            self.register_buffer("child_idx", torch.cat(child_chunks, dim=0), persistent=False)
        else:
            self.register_buffer("parent_idx", torch.empty(0, dtype=torch.long), persistent=False)
            self.register_buffer("child_idx", torch.empty(0, dtype=torch.long), persistent=False)


def extract_candidate_features(
    shared_features: Tensor,
    min_level: int,
    max_capacity: int,
) -> Tensor:
    """对 ``shared_features [B, D, H', W']`` 固定跑满静态多尺度池化 ``[B, N_cand_cap, D]``。

    不在 ``2**max_capacity > min(H', W')`` 时抛出 ``ValueError``；超出当前分辨率的层由
    前向纯张量掩码 ``depths <= active_max_t`` 屏蔽，保证不同分辨率走一致的计算图。
    """
    if shared_features.ndim != 4:
        raise ValueError(
            f"shared_features must be 4D [B, D, H', W'], got {tuple(shared_features.shape)}"
        )
    if min_level < 0 or max_capacity < min_level:
        raise ValueError(
            f"Expected 0 <= min_level <= max_capacity, got [{min_level}, {max_capacity}]"
        )
    chunks: list[Tensor] = []
    for level in range(min_level, max_capacity + 1):
        side = 1 << level
        pooled = F.adaptive_avg_pool2d(shared_features, (side, side))
        chunks.append(pooled.flatten(2).transpose(1, 2))
    return torch.cat(chunks, dim=1)


class RegionScorer(nn.Module):
    """轻量区域打分头：``LayerNorm → Linear(bias=False) + active depth_bias``。"""

    def __init__(
        self,
        dim: int,
        min_level: int = CAND_MIN_LEVEL_DEFAULT,
        max_capacity: int = CAND_MAX_LEVEL_LIMIT,
    ) -> None:
        super().__init__()
        if min_level < 0 or max_capacity < min_level:
            raise ValueError(
                f"Expected 0 <= min_level <= max_capacity, got [{min_level}, {max_capacity}]"
            )
        self.min_level = min_level
        self.max_capacity = max_capacity
        self.norm = nn.LayerNorm(dim, bias=False)
        self.proj = nn.Linear(dim, 1, bias=False)
        self.depth_bias = nn.Embedding(max_capacity - min_level + 1, 1)
        nn.init.zeros_(self.depth_bias.weight)

    def forward(self, cand_features: Tensor, cand_depths: Tensor) -> Tensor:
        idx = (cand_depths - self.min_level).clamp(0, self.max_capacity - self.min_level)
        bias = self.depth_bias(idx)
        return (self.proj(self.norm(cand_features)) + bias).squeeze(-1)


class UniformGridGenerator(nn.Module):
    """2 幂精确均匀网格生成器，复用 ``QuadtreeCandidateGrid`` 静态 buffer。"""

    def __init__(
        self,
        grid_level: int,
        level_capacity: int = MAX_LEVEL_CAPACITY,
    ) -> None:
        super().__init__()
        if not (0 <= grid_level <= level_capacity):
            raise ValueError(
                f"Expected 0 <= grid_level <= level_capacity, "
                f"got grid_level={grid_level}, level_capacity={level_capacity}"
            )
        self.grid_level = grid_level
        self.level_capacity = level_capacity
        self.grid = QuadtreeCandidateGrid(
            min_level=grid_level,
            max_capacity=grid_level,
            level_capacity=level_capacity,
        )
        self.num_tokens = self.grid.num_candidates

    @property
    def norm_boxes(self) -> Tensor:
        return self.grid.norm_boxes

    @property
    def depths(self) -> Tensor:
        return self.grid.depths

    @property
    def paths(self) -> Tensor:
        return self.grid.paths

    @property
    def hilbert_order(self) -> Tensor:
        return self.grid.hilbert_order


__all__ = [
    "QuadtreeCandidateGrid",
    "RegionScorer",
    "UniformGridGenerator",
    "extract_candidate_features",
]
