"""Stage 4: 静态几何契约 ``FractalGeometry`` 与多根森林测地距离 ``tree_geodesic_distance``。

- ``FractalGeometry`` 显式持有 ``cx_cy``、成对 ``cos_phi`` / ``sin_phi``、``q_loc``、
  ``depths`` 与 ``root_id``，支持块外单次预计算并在 ``STE-2c`` 探测与 12 层主干间零重复复用。
- ``tree_geodesic_distance(geom)`` 直接消费 ``FractalGeometry``，含虚拟超根项
  ``+2 · 1[r_i ≠ r_j]``，CLS 行列（``depth == 0``）与 padding（``depth < 0``）严格置 ``0``。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class FractalGeometry:
    """不可变几何张量包（任意前导维 ``...``，如 ``[N_cand]``、``[B, S]`` 或 ``[B, N_int, 4]``）。"""

    cx_cy: Tensor  # [..., 2] float32
    cos_phi: Tensor  # [..., phys_dim // 2] float32 (phys_dim == 0 时为 [..., 0])
    sin_phi: Tensor  # [..., phys_dim // 2] float32 (phys_dim == 0 时为 [..., 0])
    q_loc: Tensor  # [..., l_active] int64
    depths: Tensor  # [...] int64 (-1=padding, 0=CLS, >=1=patch)
    root_id: Tensor  # [...] int64 (单根恒 0)
    std_quads: Tensor | None = None  # [..., l_active] int64 静态预计算 D4 几何象限

    def gather(self, indices: Tensor) -> "FractalGeometry":
        """沿节点维（``[N_cand, ...]``）按 ``indices [B, K]`` 聚集为 ``[B, K, ...]``。"""
        bsz, k = indices.shape
        idx_2 = indices.unsqueeze(-1).expand(bsz, k, self.cx_cy.shape[-1])
        idx_p = indices.unsqueeze(-1).expand(bsz, k, self.cos_phi.shape[-1])
        idx_q = indices.unsqueeze(-1).expand(bsz, k, self.q_loc.shape[-1])

        def _exp(t: Tensor) -> Tensor:
            return t.unsqueeze(0).expand(bsz, *t.shape)

        gathered_quads = (
            _exp(self.std_quads).gather(1, idx_q) if self.std_quads is not None else None
        )
        return FractalGeometry(
            cx_cy=_exp(self.cx_cy).gather(1, idx_2),
            cos_phi=_exp(self.cos_phi).gather(1, idx_p),
            sin_phi=_exp(self.sin_phi).gather(1, idx_p),
            q_loc=_exp(self.q_loc).gather(1, idx_q),
            depths=_exp(self.depths).gather(1, indices),
            root_id=_exp(self.root_id).gather(1, indices),
            std_quads=gathered_quads,
        )

    def with_depths(self, depths: Tensor) -> "FractalGeometry":
        """替换 ``depths``（如将余槽标记为 ``-1`` padding）。"""
        return FractalGeometry(
            cx_cy=self.cx_cy,
            cos_phi=self.cos_phi,
            sin_phi=self.sin_phi,
            q_loc=self.q_loc,
            depths=depths,
            root_id=self.root_id,
            std_quads=self.std_quads,
        )

    def slice_children(self, child_idx: Tensor) -> "FractalGeometry":
        """按 ``child_idx [N_int, 4]`` 从静态 ``[N_cand, ...]`` 视图切片出 ``[N_int, 4, ...]``。"""
        return FractalGeometry(
            cx_cy=self.cx_cy[child_idx],
            cos_phi=self.cos_phi[child_idx],
            sin_phi=self.sin_phi[child_idx],
            q_loc=self.q_loc[child_idx],
            depths=self.depths[child_idx],
            root_id=self.root_id[child_idx],
            std_quads=self.std_quads[child_idx] if self.std_quads is not None else None,
        )

    def prepend_cls(self) -> "FractalGeometry":
        """在 ``[B, K, ...]`` 前置 1 个 CLS sentinel（``d=0, R=I, cx=cy=0, r=0``）。"""
        bsz = self.depths.shape[0]
        cls = FractalGeometry.cls_sentinel(
            batch_size=bsz,
            phys_half_dim=self.cos_phi.shape[-1],
            l_active=self.q_loc.shape[-1],
            device=self.depths.device,
        )
        std_quads = (
            torch.cat((cls.std_quads, self.std_quads), dim=1)
            if self.std_quads is not None and cls.std_quads is not None
            else None
        )
        return FractalGeometry(
            cx_cy=torch.cat((cls.cx_cy, self.cx_cy), dim=1),
            cos_phi=torch.cat((cls.cos_phi, self.cos_phi), dim=1),
            sin_phi=torch.cat((cls.sin_phi, self.sin_phi), dim=1),
            q_loc=torch.cat((cls.q_loc, self.q_loc), dim=1),
            depths=torch.cat((cls.depths, self.depths), dim=1),
            root_id=torch.cat((cls.root_id, self.root_id), dim=1),
            std_quads=std_quads,
        )

    def to_device(self, device: torch.device) -> "FractalGeometry":
        return FractalGeometry(
            cx_cy=self.cx_cy.to(device=device),
            cos_phi=self.cos_phi.to(device=device),
            sin_phi=self.sin_phi.to(device=device),
            q_loc=self.q_loc.to(device=device),
            depths=self.depths.to(device=device),
            root_id=self.root_id.to(device=device),
            std_quads=self.std_quads.to(device=device) if self.std_quads is not None else None,
        )

    @classmethod
    def cls_sentinel(
        cls,
        batch_size: int,
        phys_half_dim: int,
        l_active: int,
        device: torch.device | str = "cpu",
    ) -> "FractalGeometry":
        """规范 CLS / 探针 ``d=0, R=I`` sentinel（``[B, 1, ...]``）。"""
        return cls(
            cx_cy=torch.zeros(batch_size, 1, 2, dtype=torch.float32, device=device),
            cos_phi=torch.ones(batch_size, 1, phys_half_dim, dtype=torch.float32, device=device),
            sin_phi=torch.zeros(batch_size, 1, phys_half_dim, dtype=torch.float32, device=device),
            q_loc=torch.zeros(batch_size, 1, l_active, dtype=torch.long, device=device),
            depths=torch.zeros(batch_size, 1, dtype=torch.long, device=device),
            root_id=torch.zeros(batch_size, 1, dtype=torch.long, device=device),
            std_quads=torch.zeros(batch_size, 1, l_active, dtype=torch.long, device=device),
        )


def common_ancestor_depth(paths: Tensor, depths: Tensor | None = None) -> Tensor:
    """最长公共前缀长度（支持 ``[B, N, L] -> [B, N, N]`` 与 ``[N, L] -> [N, N]``）。"""
    if paths.ndim not in (2, 3):
        raise ValueError(f"paths must be [N, L] or [B, N, L], got {tuple(paths.shape)}")
    levels = torch.arange(paths.shape[-1], device=paths.device, dtype=torch.long)
    if depths is not None:
        valid = levels.view((1,) * (paths.ndim - 1) + (-1,)) < depths.unsqueeze(-1)
    else:
        valid = None

    if paths.ndim == 2:
        match = paths.unsqueeze(1) == paths.unsqueeze(0)
        if valid is not None:
            match = match & valid.unsqueeze(1) & valid.unsqueeze(0)
        return match.cumprod(dim=-1).sum(dim=-1)

    match = paths.unsqueeze(2) == paths.unsqueeze(1)
    if valid is not None:
        match = match & valid.unsqueeze(2) & valid.unsqueeze(1)
    return match.cumprod(dim=-1).sum(dim=-1)


def tree_geodesic_distance(geom: FractalGeometry) -> Tensor:
    """多根森林测地距离 ``[B, 1, S, S]``（直接消费 ``FractalGeometry``）。

    公式（Patch-Patch ``d_i >= 1 且 d_j >= 1``）：
        ``d_forest(i, j) = d_i + d_j - 2 · LCA_local(i, j) · 1[r_i = r_j] + 2 · 1[r_i ≠ r_j]``

    CLS 行列（``d == 0``）与 padding（``d < 0``）统一置 ``0.0``。
    """
    depths = geom.depths
    q_loc = geom.q_loc
    root_id = geom.root_id
    if depths.ndim == 1:
        depths = depths.unsqueeze(0)
        q_loc = q_loc.unsqueeze(0)
        root_id = root_id.unsqueeze(0)

    lca = common_ancestor_depth(q_loc, depths=depths)  # [B, S, S]
    same_root = root_id.unsqueeze(2) == root_id.unsqueeze(1)
    d_i = depths.unsqueeze(2)
    d_j = depths.unsqueeze(1)
    dist = d_i + d_j - 2 * torch.where(same_root, lca, torch.zeros_like(lca))
    dist = dist + torch.where(same_root, torch.zeros_like(lca), torch.full_like(lca, 2))
    both_patch = (d_i >= 1) & (d_j >= 1)
    dist = torch.where(both_patch, dist.clamp(min=0), torch.zeros_like(dist))
    return dist.to(dtype=torch.float32).unsqueeze(1)


def compact_valid_order(keys: Tensor, valid_mask: Tensor) -> Tensor:
    """将无效候选排序键置为 ``long`` 最大值沉底后做稳定排序。"""
    keys_long = keys.to(dtype=torch.long)
    valid = valid_mask.to(device=keys_long.device, dtype=torch.bool)
    sentinel = torch.full_like(keys_long, torch.iinfo(torch.long).max)
    return torch.argsort(torch.where(valid, keys_long, sentinel), dim=-1, stable=True)


__all__ = [
    "FractalGeometry",
    "common_ancestor_depth",
    "compact_valid_order",
    "tree_geodesic_distance",
]
