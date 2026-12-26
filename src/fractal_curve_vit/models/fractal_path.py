"""向量化四叉树路径编码。

数学契约
========
象限（0=左上, 1=右上, 2=左下, 3=右下）::

    q_l = bit(x, L - 1 - l) + 2 * bit(y, L - 1 - l)

区域中心先量化到 ``2^L`` 网格，再套用同一公式。旋转状态是翻转指示
``q ∈ {0, 3}`` 的前缀积；旋转方向是同一指示的前缀和，再钳到 ``{0, 1, 2, 3}``（源实现的饱和语义，不是环绕模 4）。共同祖先
深度是逐层相等指示的前缀积之和。

热路径只做移位、比较和累积，不调用 host sync，也不禁用 Dynamo。
阶数 L 是构造期常量，arange(L) 不依赖张量值。
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from fractal_curve_vit.core.constants import EMBEDDING_INIT_STD
from fractal_curve_vit.core.curve_hilbert import HilbertCurve


def quadrant_paths(x: torch.Tensor, y: torch.Tensor, max_level: int) -> torch.Tensor:
    """把网格坐标编成四叉树路径。

    Args:
        x: 任意前导维的 x 坐标。
        y: 与 ``x`` 同形的 y 坐标。
        max_level: 路径长度 ``L``。``0`` 返回末维为空的 long 张量。

    Returns:
        ``[*x.shape, L]``，元素属于 ``{0, 1, 2, 3}``。
    """
    if x.shape != y.shape:
        raise ValueError(f"x and y must share a shape, got {tuple(x.shape)} and {tuple(y.shape)}")
    x_long = x.to(dtype=torch.long)
    y_long = y.to(dtype=torch.long)
    if max_level == 0:
        return x_long.new_empty(x_long.shape + (0,))

    shifts = max_level - 1 - torch.arange(max_level, device=x_long.device)
    view = (1,) * x_long.ndim + (max_level,)
    qx = (x_long.unsqueeze(-1) >> shifts.view(view)) & 1
    qy = (y_long.unsqueeze(-1) >> shifts.view(view)) & 1
    return qx + (qy << 1)


def quadrant_paths_from_regions(
    regions: torch.Tensor,
    image_size: int | tuple[int, int],
    max_level: int,
) -> torch.Tensor:
    """由包围盒中心计算四叉树路径。

    Args:
        regions: ``[..., 4]``，顺序为 ``(x1, y1, x2, y2)``。中心用整数中点。
        image_size: 边长，或 ``(H, W)``。非方形时取较大边，与 Hilbert 方形网格对齐。
        max_level: 路径长度。

    Returns:
        ``[*regions.shape[:-1], L]``。中心超出网格时钳到最后一个格子。
    """
    if regions.shape[-1] != 4:
        raise ValueError(f"regions must end with 4 box coordinates, got {tuple(regions.shape)}")
    img_size = max(image_size) if isinstance(image_size, tuple) else image_size
    safe_img_size = max(1, int(img_size))
    grid_size = 1 << max_level if max_level > 0 else 1

    cx = (regions[..., 0] + regions[..., 2]) // 2
    cy = (regions[..., 1] + regions[..., 3]) // 2
    gx = (cx * grid_size // safe_img_size).clamp(0, grid_size - 1)
    gy = (cy * grid_size // safe_img_size).clamp(0, grid_size - 1)
    return quadrant_paths(gx, gy, max_level)


def hilbert_order_from_boxes(
    boxes: torch.Tensor,
    image_size: int | tuple[int, int],
    max_level: int,
) -> torch.Tensor:
    """候选中心在 ``2^L`` 网格上的 Hilbert 距离稳定排序。"""
    if boxes.shape[-1] != 4:
        raise ValueError(f"boxes must end with 4 coordinates, got {tuple(boxes.shape)}")
    img_size = max(image_size) if isinstance(image_size, tuple) else image_size
    safe_img_size = max(1, int(img_size))
    grid_size = 1 << max_level if max_level > 0 else 1
    cx = (boxes[..., 0] + boxes[..., 2]) // 2
    cy = (boxes[..., 1] + boxes[..., 3]) // 2
    gx = (cx * grid_size // safe_img_size).clamp(0, grid_size - 1)
    gy = (cy * grid_size // safe_img_size).clamp(0, grid_size - 1)
    distance = HilbertCurve.xy_to_d_batch(
        grid_size,
        gx.to(dtype=torch.long),
        gy.to(dtype=torch.long),
    )
    return torch.argsort(distance, dim=-1, stable=True)


def coords_from_paths(
    paths: torch.Tensor,
    depths: torch.Tensor,
    max_level: int,
    center: bool = False,
) -> torch.Tensor:
    """把四叉树路径还原成归一化坐标。

    这是 ``quadrant_paths`` 的逆，在深度掩码之内::

        q = bit(x) + 2 * bit(y)
        x = Σ_{l < depth} (q_l & 1) · 2^{L-1-l}
        y = Σ_{l < depth} ((q_l >> 1) & 1) · 2^{L-1-l}

    返回值再除以 ``2^L``，落在 ``[0, 1)``。高位是 y，不是 x。
    当 ``center=True`` 时，对 ``depth >= 1`` 叠加半格中心偏移 ``2^{-(depth+1)}``，
    并对 ``depth <= 0``（CLS 与 padding）置零 ``(0, 0)``。
    """
    if max_level == 0:
        return paths.new_zeros(paths.shape[:-1] + (2,), dtype=torch.float32)
    encoded = paths.to(dtype=torch.long)
    levels = torch.arange(max_level, device=encoded.device)
    view = (1,) * (encoded.ndim - 1) + (max_level,)
    valid = levels.view(view) < depths.unsqueeze(-1)
    scale = (1 << (max_level - 1 - levels)).view(view)
    weight = scale * valid.to(dtype=torch.long)
    x = ((encoded & 1) * weight).sum(dim=-1)
    y = (((encoded >> 1) & 1) * weight).sum(dim=-1)
    grid = float(1 << max_level)
    coords = torch.stack((x, y), dim=-1).to(dtype=torch.float32) / grid
    if center:
        active = depths >= 1
        half_cell = 0.5 * torch.exp2(-depths.clamp(1, max_level).to(dtype=torch.float32))
        coords = (coords + half_cell.unsqueeze(-1)) * active.to(dtype=torch.float32).unsqueeze(-1)
    return coords


def rotation_states(paths: torch.Tensor) -> torch.Tensor:
    """翻转指示的前缀积：``r[l] = ∏_{k≤l} 1[q_k ∈ {0, 3}]``。"""
    flip = (paths == 0) | (paths == 3)
    return flip.cumprod(dim=-1).to(dtype=torch.long)


def rotation_directions(paths: torch.Tensor) -> torch.Tensor:
    """翻转次数的前缀和，钳到 ``{0, 1, 2, 3}``。

    这是源实现的饱和语义：第五次翻转仍停在 3，不环绕回 0。
    """
    flip_count = ((paths == 0) | (paths == 3)).to(dtype=torch.long)
    return flip_count.cumsum(dim=-1).clamp(0, 3)


def common_ancestor_depth(
    paths: torch.Tensor,
    chunk_size: int = 64,
    depths: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """最长公共前缀长度。

    ``[N, L] → [N, N]``，``[B, N, L] → [B, N, N]``。三维输入按
    ``chunk_size`` 分块，峰值中间张量是 ``O(B · chunk² · L)`` 而不是
    ``O(B · N² · L)``。当传入 ``depths`` 时，只比较双方均有效的深度前缀
    （``l < depth_i`` 且 ``l < depth_j``），确保 CLS（depth=0）对称且
    padding（depth<0）不产生虚假公共祖先。
    """
    if paths.ndim not in (2, 3):
        raise ValueError(f"paths must be [N, L] or [B, N, L], got {tuple(paths.shape)}")
    valid: Optional[torch.Tensor] = None
    if depths is not None:
        levels = torch.arange(paths.shape[-1], device=paths.device)
        valid = levels.view((1,) * (paths.ndim - 1) + (-1,)) < depths.unsqueeze(-1)
    if paths.ndim == 2:
        match = paths.unsqueeze(1) == paths.unsqueeze(0)
        if valid is not None:
            match = match & valid.unsqueeze(1) & valid.unsqueeze(0)
        return match.cumprod(dim=-1).sum(dim=-1)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    batch, num_tokens, _ = paths.shape
    result = paths.new_zeros(batch, num_tokens, num_tokens)
    for i in range(0, num_tokens, chunk_size):
        i_end = min(i + chunk_size, num_tokens)
        left = paths[:, i:i_end, :].unsqueeze(2)
        left_valid = valid[:, i:i_end, :].unsqueeze(2) if valid is not None else None
        for j in range(0, num_tokens, chunk_size):
            j_end = min(j + chunk_size, num_tokens)
            right = paths[:, j:j_end, :].unsqueeze(1)
            match = left == right
            if left_valid is not None and valid is not None:
                match = match & left_valid & valid[:, j:j_end, :].unsqueeze(1)
            result[:, i:i_end, j:j_end] = match.cumprod(dim=-1).sum(dim=-1)
    return result


def lca_attention_bias(
    paths: torch.Tensor,
    depths: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """共同祖先深度作为注意力加性偏置，对角线清零。

    返回 ``[B, 1, N, N]``。数学 LCA 的对角线仍由 ``common_ancestor_depth`` 保留。
    """
    bias = common_ancestor_depth(paths, depths=depths).to(dtype=torch.float32)
    if bias.ndim == 2:
        bias = bias.unsqueeze(0)
    bias = bias.clone()
    bias.diagonal(dim1=-2, dim2=-1).zero_()
    return bias.unsqueeze(1)


class VectorizedPathEncoder:
    """无配置对象的路径编码入口。方法与函数式 API 共用同一实现。"""

    compute_quadrant_paths = staticmethod(quadrant_paths)
    compute_paths_from_regions = staticmethod(quadrant_paths_from_regions)
    compute_common_ancestor_depth = staticmethod(common_ancestor_depth)


class OrientationExtractor(nn.Module):
    """把旋转方向映成可学习嵌入。

    给定深度时，只累加 ``l < depth`` 的方向再钳到 ``{0,1,2,3}``。
    未给深度时，对层级取均值后做同样的钳制。查表索引必须是 long。
    """

    def __init__(self, embedding_dim: int = 64) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.direction_embedding = nn.Embedding(4, embedding_dim)
        nn.init.normal_(self.direction_embedding.weight, std=EMBEDDING_INIT_STD)

    def forward(
        self,
        paths: torch.Tensor,
        depths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        directions = rotation_directions(paths)
        if depths is None:
            index = directions.to(dtype=torch.float32).mean(dim=-1).clamp(0, 3).to(dtype=torch.long)
        else:
            levels = torch.arange(paths.shape[-1], device=paths.device)
            valid = levels.view((1,) * (paths.ndim - 1) + (-1,)) < depths.unsqueeze(-1)
            index = (directions * valid).sum(dim=-1).clamp(0, 3).to(dtype=torch.long)
        return self.direction_embedding(index)

    def orientation_mask(self, paths: torch.Tensor) -> torch.Tensor:
        """翻转位置为 ``-π/2``，其余为 0。"""
        return rotation_states(paths).to(dtype=torch.float32) * (-math.pi / 2)


def compact_valid_order(keys: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """将无效候选（``valid_mask == False``）排序键置为 ``long`` 最大值沉底后做稳定排序。"""
    keys_long = keys.to(dtype=torch.long)
    valid = valid_mask.to(device=keys_long.device, dtype=torch.bool)
    sentinel = torch.full_like(keys_long, torch.iinfo(torch.long).max)
    return torch.argsort(torch.where(valid, keys_long, sentinel), dim=-1, stable=True)


__all__ = [
    "OrientationExtractor",
    "VectorizedPathEncoder",
    "common_ancestor_depth",
    "compact_valid_order",
    "lca_attention_bias",
    "coords_from_paths",
    "quadrant_paths",
    "hilbert_order_from_boxes",
    "quadrant_paths_from_regions",
    "rotation_directions",
    "rotation_states",
]
