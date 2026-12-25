"""分辨率无关的四叉树候选网格与轻量区域打分头。

- ``QuadtreeCandidateGrid``：构造期按 PyTorch ``(gy, gx)`` 行主序预计算并注册
  归一化 ``[0, 1]`` 静态非持久化 buffer（零运行时 dict 缓存、零图断裂、自动设备迁移），
  复用 ``fractal_path.quadrant_paths`` 与 ``HilbertCurve.xy_to_d_batch``。
- ``extract_candidate_features``：对 ``SharedConv`` 特征做静态多尺度 ``adaptive_avg_pool2d``。
- ``RegionScorer``：``LayerNorm → Linear(bias=False) + active depth_bias``（参数量 < 3K，
  满足 A6 上限 < 10K）。
- ``UniformGridGenerator``：2 幂精确均匀网格基线。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from fractal_curve_vit.core.curve_hilbert import HilbertCurve
from fractal_curve_vit.models.fractal_path import quadrant_paths


class QuadtreeCandidateGrid(nn.Module):
    """按 ``(gy, gx)`` 行主序预计算的静态归一化四叉树候选池。"""

    def __init__(
        self,
        cand_min_level: int = 1,
        cand_max_level: int = 4,
        max_level: int = 4,
    ) -> None:
        super().__init__()
        if not (0 <= cand_min_level <= cand_max_level <= max_level):
            raise ValueError(
                f"Expected 0 <= cand_min_level <= cand_max_level <= max_level, "
                f"got cand_min_level={cand_min_level}, cand_max_level={cand_max_level}, max_level={max_level}"
            )
        self.cand_min_level = cand_min_level
        self.cand_max_level = cand_max_level
        self.max_level = max_level

        grid_max = 1 << max_level if max_level > 0 else 1
        box_chunks: list[Tensor] = []
        depth_chunks: list[Tensor] = []
        path_chunks: list[Tensor] = []
        dist_chunks: list[Tensor] = []
        parent_chunks: list[Tensor] = []
        child_chunks: list[Tensor] = []

        level_offset: dict[int, int] = {}
        offset = 0
        for level in range(cand_min_level, cand_max_level + 1):
            side = 1 << level
            count = side * side
            level_offset[level] = offset

            # 行主序 (gy, gx)，与 adaptive_avg_pool2d.flatten(2).transpose(1, 2) 严格 1:1 对齐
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
            shift = max_level - level
            paths = quadrant_paths(gx_f << shift, gy_f << shift, max_level)

            cx_grid = (((gx_f * 2 + 1) * grid_max) // (2 * side)).clamp(0, grid_max - 1)
            cy_grid = (((gy_f * 2 + 1) * grid_max) // (2 * side)).clamp(0, grid_max - 1)
            distances = HilbertCurve.xy_to_d_batch(grid_max, cx_grid, cy_grid)

            box_chunks.append(boxes)
            depth_chunks.append(torch.full((count,), level, dtype=torch.long))
            path_chunks.append(paths)
            dist_chunks.append(distances)

            if level > cand_min_level:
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
    cand_min_level: int,
    cand_max_level: int,
) -> Tensor:
    """对 ``shared_features [B, D, H', W']`` 按静态多尺度池化提取候选特征 ``[B, N_cand, D]``。"""
    if shared_features.ndim != 4:
        raise ValueError(
            f"shared_features must be 4D [B, D, H', W'], got {tuple(shared_features.shape)}"
        )
    if cand_min_level < 0 or cand_max_level < cand_min_level:
        raise ValueError(
            f"Expected 0 <= cand_min_level <= cand_max_level, got [{cand_min_level}, {cand_max_level}]"
        )
    min_spatial = min(int(shared_features.shape[-2]), int(shared_features.shape[-1]))
    max_grid = 1 << cand_max_level
    if max_grid > min_spatial:
        raise ValueError(
            f"2**cand_max_level ({max_grid}) exceeds shared_features min spatial size ({min_spatial})"
        )
    chunks: list[Tensor] = []
    for level in range(cand_min_level, cand_max_level + 1):
        side = 1 << level
        pooled = F.adaptive_avg_pool2d(shared_features, (side, side))
        chunks.append(pooled.flatten(2).transpose(1, 2))
    return torch.cat(chunks, dim=1)


class RegionScorer(nn.Module):
    """轻量区域打分头：``LayerNorm → Linear(bias=False) + active depth_bias``。"""

    def __init__(self, dim: int, cand_min_level: int, cand_max_level: int) -> None:
        super().__init__()
        if cand_min_level < 0 or cand_max_level < cand_min_level:
            raise ValueError(
                f"Expected 0 <= cand_min_level <= cand_max_level, got [{cand_min_level}, {cand_max_level}]"
            )
        self.cand_min_level = cand_min_level
        self.cand_max_level = cand_max_level
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, 1, bias=False)
        self.depth_bias = nn.Embedding(cand_max_level - cand_min_level + 1, 1)
        nn.init.zeros_(self.depth_bias.weight)

    def forward(self, cand_features: Tensor, cand_depths: Tensor) -> Tensor:
        idx = (cand_depths - self.cand_min_level).clamp(0, self.cand_max_level - self.cand_min_level)
        bias = self.depth_bias(idx)
        return (self.proj(self.norm(cand_features)) + bias).squeeze(-1)


class UniformGridGenerator(nn.Module):
    """2 幂精确均匀网格生成器，复用 ``QuadtreeCandidateGrid`` 静态 buffer。"""

    def __init__(self, grid_level: int, max_level: int) -> None:
        super().__init__()
        if not (0 <= grid_level <= max_level):
            raise ValueError(
                f"Expected 0 <= grid_level <= max_level, got grid_level={grid_level}, max_level={max_level}"
            )
        self.grid_level = grid_level
        self.max_level = max_level
        self.grid = QuadtreeCandidateGrid(
            cand_min_level=grid_level,
            cand_max_level=grid_level,
            max_level=max_level,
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
