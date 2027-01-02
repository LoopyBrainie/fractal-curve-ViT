"""分辨率无关的四叉树候选网格、精确黎曼金字塔正交 ANOVA 与低秩球面 RegionScorer。

- ``QuadtreeCandidateGrid``：构造期预计算 ``norm_boxes``、``depths``、``paths``、
  ``d4_post_states``、``hilbert_rank``、``parent_idx``、``child_idx[N_int, 4]`` 等
  ``persistent=False`` 静态 buffer。
- ``build_riemann_projection_1d`` / ``extract_riemann_pyramid_and_anova``：
  单次 1D 精确黎曼矩阵 ``einsum`` 得顶层 ``μ^(L_cand)``，逐级 ``avg_pool2d(2, 2)``
  递推，并在 FP32 岛内计算树可消解二阶矩与正交 ANOVA 统计 ``(e_hat, g_bet, g_wit)``。
- ``RegionScorer``：自适应低秩球面 MLP + ANOVA 标量 MLP + ``depth_bias`` + 冷启动率失真先验
  （``D=384`` 时参数量 ``< 6.5K``，满足 A6 ``< 10K``）。
- ``UniformGridGenerator``：2 幂精确均匀网格基线。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from fractal_curve_vit.core.constants import (
    ANOVA_SNR_SCALE,
    CAND_MAX_LEVEL_LIMIT,
    CAND_MIN_LEVEL_DEFAULT,
    D4_GEOM_TABLE,
    D4_NEXT_TABLE,
    EPS,
    SCORER_RANK_BUDGET,
)
from fractal_curve_vit.core.curve_hilbert import HilbertCurve


def _quadrant_paths(x: Tensor, y: Tensor, max_level: int) -> Tensor:
    """将网格坐标 ``(x, y)`` 编成 ``max_level`` 长四叉树路径 ``q = (y << 1) | x``。"""
    if max_level == 0:
        return x.new_empty(x.shape + (0,), dtype=torch.long)
    shifts = max_level - 1 - torch.arange(max_level, device=x.device, dtype=torch.long)
    view = (1,) * x.ndim + (max_level,)
    qx = (x.to(torch.long).unsqueeze(-1) >> shifts.view(view)) & 1
    qy = (y.to(torch.long).unsqueeze(-1) >> shifts.view(view)) & 1
    return qx + (qy << 1)


def _compute_d4_post_states_and_std_quads(
    paths: Tensor, depths: Tensor
) -> tuple[Tensor, Tensor]:
    """从 ``init_state = 0 (e)`` 按 ``D4_NEXT_TABLE`` / ``D4_GEOM_TABLE`` 递推
    post-step 状态与每层几何映射象限 ``std_quads [N, max_l]``。
    """
    n, max_l = paths.shape
    state = torch.zeros(n, dtype=torch.long, device=paths.device)
    next_lut = D4_NEXT_TABLE.to(device=paths.device, dtype=torch.long)
    geom_lut = D4_GEOM_TABLE.to(device=paths.device, dtype=torch.long)
    geom_cols: list[Tensor] = []
    for level in range(max_l):
        active = depths > level
        q_l = paths[:, level].clamp(0, 3)
        geom_q = geom_lut[state, q_l]
        geom_cols.append(torch.where(active, geom_q, torch.zeros_like(geom_q)))
        next_s = next_lut[state, q_l]
        state = torch.where(active, next_s, state)
    std_quads = (
        torch.stack(geom_cols, dim=-1)
        if geom_cols
        else paths.new_empty(n, 0, dtype=torch.long)
    )
    return state, std_quads


class QuadtreeCandidateGrid(nn.Module):
    """预计算静态四叉树候选池（默认 ``d=1..4``，``N_cand=340``，``N_internal=84``）。"""

    def __init__(
        self,
        *,
        min_level: int = CAND_MIN_LEVEL_DEFAULT,
        max_capacity: int = CAND_MAX_LEVEL_LIMIT,
    ) -> None:
        super().__init__()
        if not (1 <= min_level <= max_capacity):
            raise ValueError(
                f"Expected 1 <= min_level <= max_capacity, got [{min_level}, {max_capacity}]"
            )
        self.min_level = min_level
        self.max_capacity = max_capacity
        self.level_capacity = max_capacity

        grid_max = 1 << max_capacity
        box_chunks: list[Tensor] = []
        center_chunks: list[Tensor] = []
        depth_chunks: list[Tensor] = []
        path_chunks: list[Tensor] = []
        dist_chunks: list[Tensor] = []
        parent_chunks: list[Tensor] = []
        child_rows: list[Tensor] = []
        internal_depth_chunks: list[Tensor] = []
        level_slices: list[tuple[int, int, int]] = []

        level_offset: dict[int, int] = {}
        offset = 0
        for level in range(min_level, max_capacity + 1):
            side = 1 << level
            count = side * side
            level_offset[level] = offset
            level_slices.append((offset, count, side))

            gy, gx = torch.meshgrid(
                torch.arange(side, dtype=torch.long),
                torch.arange(side, dtype=torch.long),
                indexing="ij",
            )
            gy_f = gy.reshape(-1)
            gx_f = gx.reshape(-1)
            side_f = float(side)

            x1 = gx_f.to(torch.float32) / side_f
            y1 = gy_f.to(torch.float32) / side_f
            x2 = (gx_f + 1).to(torch.float32) / side_f
            y2 = (gy_f + 1).to(torch.float32) / side_f
            boxes = torch.stack((x1, y1, x2, y2), dim=-1)
            centers = torch.stack((0.5 * (x1 + x2), 0.5 * (y1 + y2)), dim=-1)

            shift = max_capacity - level
            paths = _quadrant_paths(gx_f << shift, gy_f << shift, max_capacity)

            # 节点在 2^max_capacity 网格上的首子叶 Hilbert 序（保证前缀子树连续）
            hx = gx_f << shift
            hy = gy_f << shift
            distances = HilbertCurve.xy_to_d_batch(grid_max, hx, hy)

            box_chunks.append(boxes)
            center_chunks.append(centers)
            depth_chunks.append(torch.full((count,), level, dtype=torch.long))
            path_chunks.append(paths)
            dist_chunks.append(distances)

            if level == min_level:
                parent_chunks.append(torch.full((count,), -1, dtype=torch.long))
            else:
                parent_side = side // 2
                parent_idx = level_offset[level - 1] + (gy_f // 2) * parent_side + (gx_f // 2)
                parent_chunks.append(parent_idx)

            offset += count

        # 为所有内部节点（min_level <= level < max_capacity）预计算 4 子节点索引 [N_internal, 4]
        for level in range(min_level, max_capacity):
            side = 1 << level
            child_side = side * 2
            child_off = level_offset[level + 1]
            gy, gx = torch.meshgrid(
                torch.arange(side, dtype=torch.long),
                torch.arange(side, dtype=torch.long),
                indexing="ij",
            )
            gy_f = gy.reshape(-1)
            gx_f = gx.reshape(-1)
            # q=0:(0,0), q=1:(1,0), q=2:(0,1), q=3:(1,1)
            c0 = child_off + (2 * gy_f) * child_side + (2 * gx_f)
            c1 = child_off + (2 * gy_f) * child_side + (2 * gx_f + 1)
            c2 = child_off + (2 * gy_f + 1) * child_side + (2 * gx_f)
            c3 = child_off + (2 * gy_f + 1) * child_side + (2 * gx_f + 1)
            child_rows.append(torch.stack((c0, c1, c2, c3), dim=-1))
            internal_depth_chunks.append(torch.full((side * side,), level, dtype=torch.long))

        all_depths = torch.cat(depth_chunks, dim=0)
        all_paths = torch.cat(path_chunks, dim=0)
        all_distances = torch.cat(dist_chunks, dim=0)
        d4_post_states, std_quads = _compute_d4_post_states_and_std_quads(all_paths, all_depths)

        # hilbert_order: 升序排列索引；hilbert_rank: 每个节点对应的排名 [0..N_cand-1]
        sort_key = all_distances * (max_capacity + 1) + all_depths
        hilbert_order = torch.argsort(sort_key, dim=0, stable=True)
        hilbert_rank = torch.empty_like(hilbert_order)
        hilbert_rank[hilbert_order] = torch.arange(offset, dtype=torch.long)

        self.num_candidates = offset
        self.num_internal = sum((1 << (2 * lv)) for lv in range(min_level, max_capacity))
        self.level_slices: tuple[tuple[int, int, int], ...] = tuple(level_slices)

        self.register_buffer("norm_boxes", torch.cat(box_chunks, dim=0), persistent=False)
        self.register_buffer("cx_cy", torch.cat(center_chunks, dim=0), persistent=False)
        self.register_buffer("depths", all_depths, persistent=False)
        self.register_buffer("paths", all_paths, persistent=False)
        self.register_buffer("d4_post_states", d4_post_states, persistent=False)
        self.register_buffer("std_quads", std_quads, persistent=False)
        self.register_buffer("hilbert_order", hilbert_order, persistent=False)
        self.register_buffer("hilbert_rank", hilbert_rank, persistent=False)
        self.register_buffer("parent_idx", torch.cat(parent_chunks, dim=0), persistent=False)
        self.register_buffer("root_id", torch.zeros(offset, dtype=torch.long), persistent=False)
        self.register_buffer("init_dir", torch.zeros(offset, dtype=torch.long), persistent=False)
        self.register_buffer("chirality", torch.zeros(offset, dtype=torch.long), persistent=False)

        if child_rows:
            self.register_buffer("child_idx", torch.cat(child_rows, dim=0), persistent=False)
            self.register_buffer(
                "internal_depths", torch.cat(internal_depth_chunks, dim=0), persistent=False
            )
            # 内部节点在自身集合 [0..N_internal-1] 内的父索引（d=min_level 置 -1）
            int_parent = torch.cat(parent_chunks, dim=0)[: self.num_internal]
            self.register_buffer("internal_parent_idx", int_parent, persistent=False)
        else:
            self.register_buffer(
                "child_idx", torch.empty(0, 4, dtype=torch.long), persistent=False
            )
            self.register_buffer(
                "internal_depths", torch.empty(0, dtype=torch.long), persistent=False
            )
            self.register_buffer(
                "internal_parent_idx", torch.empty(0, dtype=torch.long), persistent=False
            )


def build_riemann_projection_1d(
    out_size: int,
    in_size: int,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """构造 1D 精确分式重叠黎曼投影矩阵 ``P ∈ R^{out_size × in_size}``。

    ``P[i, j] = |[i/out, (i+1)/out] ∩ [j/in, (j+1)/in]| * out``，满足每行和恒为 ``1.0``。
    纯张量算子，无 Python 循环与 host sync。
    """
    if out_size < 1 or in_size < 1:
        raise ValueError(f"out_size and in_size must be positive, got {out_size}, {in_size}")
    i = torch.arange(out_size, device=device, dtype=torch.float64).unsqueeze(1)
    j = torch.arange(in_size, device=device, dtype=torch.float64).unsqueeze(0)
    out_f = float(out_size)
    in_f = float(in_size)
    left = torch.maximum(i / out_f, j / in_f)
    right = torch.minimum((i + 1.0) / out_f, (j + 1.0) / in_f)
    overlap = (right - left).clamp(min=0.0)
    overlap = overlap / overlap.sum(dim=1, keepdim=True)
    return overlap.to(dtype=dtype)


def extract_riemann_pyramid_and_anova(
    shared_features: Tensor,
    cand_min_level: int,
    cand_max_capacity: int,
    active_max_t: Tensor | int,
) -> tuple[list[Tensor], Tensor, Tensor, Tensor]:
    """单次精确黎曼投影金字塔与 FP32 正交 ANOVA 统计提取。

    Args:
        shared_features: ``[B, D, H', W']`` Stem 输出特征图。
        cand_min_level: 候选最小深度（默认 1）。
        cand_max_capacity: 候选最大深度（默认 4）。
        active_max_t: 运行态有效最大深度（0-D long Tensor 或 int）。

    Returns:
        ``(pyramid_levels, node_feats, polar_stats, sigma_between)``：
        - ``pyramid_levels``: 按 ``cand_min_level..cand_max_capacity`` 升序排列的特征图列表；
        - ``node_feats``: ``[B, N_cand, D]``（``shared_features.dtype``）；
        - ``polar_stats``: ``[B, N_cand, 3]``（``float32``，顺序 ``(e_hat, g_bet, g_wit)``）；
        - ``sigma_between``: ``[B, N_internal]``（``float32``，供 3 阶精确树背包 DP ``η_bet`` 使用）。
    """
    if shared_features.ndim != 4:
        raise ValueError(
            f"shared_features must be 4D [B, D, H', W'], got {tuple(shared_features.shape)}"
        )
    bsz, dim, feat_h, feat_w = shared_features.shape
    device = shared_features.device
    out_dtype = shared_features.dtype
    top_side = 1 << cand_max_capacity

    # 1. 精确黎曼投影（顶层 μ^(L_cand)），FP32 岛保精度 + 空间中心化防 float32 灾难性抵消
    with torch.amp.autocast(device_type=device.type, enabled=False):
        feat_fp32 = shared_features.to(dtype=torch.float32)
        feat_mean = feat_fp32.mean(dim=(2, 3), keepdim=True)
        feat_c = feat_fp32 - feat_mean

        if feat_h == top_side and feat_w == top_side:
            mu_top = feat_fp32
            mu_c_top = feat_c
            s_top = feat_c.square().sum(dim=1, keepdim=True)
        else:
            p_h = build_riemann_projection_1d(top_side, feat_h, device=device, dtype=torch.float32)
            p_w = build_riemann_projection_1d(top_side, feat_w, device=device, dtype=torch.float32)
            mu_c_top = torch.einsum("ih,bdhw,jw->bdij", p_h, feat_c, p_w)
            mu_top = mu_c_top + feat_mean
            feat_c_sq = feat_c.square().sum(dim=1, keepdim=True)
            s_top = torch.einsum("ih,bchw,jw->bcij", p_h, feat_c_sq, p_w)

        # 2. 逐级 avg_pool2d(2, 2) 望远镜递推（从 L_cand 向下至 min_level）
        mu_by_level: dict[int, Tensor] = {cand_max_capacity: mu_top}
        mu_c_by_level: dict[int, Tensor] = {cand_max_capacity: mu_c_top}
        s_tree_by_level: dict[int, Tensor] = {cand_max_capacity: s_top}
        for lv in range(cand_max_capacity - 1, cand_min_level - 1, -1):
            mu_by_level[lv] = F.avg_pool2d(mu_by_level[lv + 1], kernel_size=2, stride=2)
            mu_c_by_level[lv] = F.avg_pool2d(mu_c_by_level[lv + 1], kernel_size=2, stride=2)
            s_tree_by_level[lv] = F.avg_pool2d(s_tree_by_level[lv + 1], kernel_size=2, stride=2)

        # 3. 严格平移不变中心化全局总方差 V_tot（使用 d=cand_min_level 均值）
        mu_c_global_sq = (
            mu_c_by_level[cand_min_level].mean(dim=(2, 3)).square().sum(dim=1, keepdim=True)
        )
        s_global = s_tree_by_level[cand_min_level].mean(dim=(2, 3))
        v_tot = ((s_global - mu_c_global_sq).clamp(min=0.0) / float(dim)) + EPS  # [B, 1]
        denom = (ANOVA_SNR_SCALE * v_tot).unsqueeze(-1)  # [B, 1, 1]

        active_max_tensor = torch.as_tensor(active_max_t, device=device, dtype=torch.long)

        stat_chunks: list[Tensor] = []
        var_bet_internal_chunks: list[Tensor] = []
        for lv in range(cand_min_level, cand_max_capacity + 1):
            mu_sq = mu_by_level[lv].square().sum(dim=1, keepdim=True)  # [B, 1, S, S]
            mu_c_sq = mu_c_by_level[lv].square().sum(dim=1, keepdim=True)  # [B, 1, S, S]
            if lv < cand_max_capacity:
                child_mu_c_sq = mu_c_by_level[lv + 1].square().sum(dim=1, keepdim=True)
                avg_child_mu_c_sq = F.avg_pool2d(child_mu_c_sq, kernel_size=2, stride=2)
                var_bet = (avg_child_mu_c_sq - mu_c_sq).clamp(min=0.0)
                child_var_wit = (s_tree_by_level[lv + 1] - child_mu_c_sq).clamp(min=0.0)
                var_wit = F.avg_pool2d(child_var_wit, kernel_size=2, stride=2).clamp(min=0.0)
                var_bet_internal_chunks.append(var_bet.flatten(2).squeeze(1))  # [B, S*S]
            else:
                var_bet = torch.zeros_like(mu_c_sq)
                var_wit = torch.zeros_like(mu_c_sq)

            e_hat = torch.log1p((mu_sq.flatten(2) / float(dim)) / denom)  # [B, 1, S*S]
            g_bet = torch.log1p((var_bet.flatten(2) / float(dim)) / denom)
            raw_g_wit = torch.log1p((var_wit.flatten(2) / float(dim)) / denom)
            lv_t = torch.tensor(lv, device=device, dtype=torch.long)
            g_wit = torch.where(
                lv_t < (active_max_tensor - 1), raw_g_wit, torch.zeros_like(raw_g_wit)
            )
            stat_chunks.append(torch.cat((e_hat, g_bet, g_wit), dim=1).transpose(1, 2))

        polar_stats = torch.cat(stat_chunks, dim=1)  # [B, N_cand, 3]
        sigma_between = (
            torch.cat(var_bet_internal_chunks, dim=1)
            if var_bet_internal_chunks
            else polar_stats.new_empty(bsz, 0)
        )

    pyramid_levels = [
        mu_by_level[lv].to(dtype=out_dtype)
        for lv in range(cand_min_level, cand_max_capacity + 1)
    ]
    node_feats = torch.cat([lvl.flatten(2).transpose(1, 2) for lvl in pyramid_levels], dim=1)
    return pyramid_levels, node_feats, polar_stats, sigma_between


class RegionScorer(nn.Module):
    """低秩球面极坐标-ANOVA 区域打分头（满足 A6 ``< 10K`` 参数预算）。"""

    def __init__(
        self,
        dim: int,
        min_level: int = CAND_MIN_LEVEL_DEFAULT,
        max_capacity: int = CAND_MAX_LEVEL_LIMIT,
    ) -> None:
        super().__init__()
        if min_level < 1 or max_capacity < min_level:
            raise ValueError(
                f"Expected 1 <= min_level <= max_capacity, got [{min_level}, {max_capacity}]"
            )
        self.dim = dim
        self.min_level = min_level
        self.max_capacity = max_capacity
        self.rank = min(16, max(1, SCORER_RANK_BUDGET // max(1, dim)))

        self.norm = nn.RMSNorm(dim, elementwise_affine=False)
        self.w1 = nn.Linear(dim, self.rank, bias=False)
        self.w2 = nn.Linear(self.rank, 1, bias=False)
        nn.init.zeros_(self.w2.weight)

        self.stat_mlp_in = nn.Linear(3, 16, bias=True)
        self.stat_mlp_out = nn.Linear(16, 1, bias=True)
        nn.init.zeros_(self.stat_mlp_out.weight)
        nn.init.zeros_(self.stat_mlp_out.bias)

        # 冷启动率失真先验：w_rd * (g_bet - d_R * ln 4)，温和正初值 +0.25
        self.rd_prior_weight = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        self.depth_bias = nn.Embedding(max_capacity - min_level + 1, 1)
        nn.init.zeros_(self.depth_bias.weight)

    def forward(
        self,
        cand_features: Tensor,
        cand_depths: Tensor,
        polar_stats: Tensor,
        *,
        sigma_between: Tensor | None = None,
    ) -> Tensor:
        """计算候选得分 ``[B, N]``（FP32 输出；支持仅传入前 ``N_int`` 个内部节点）。"""
        del sigma_between  # 局部率失真先验已由 g_bet 精确编码且严格有界于 [0, ln(1/ANOVA_SNR_SCALE+1)]
        with torch.amp.autocast(device_type=cand_features.device.type, enabled=False):
            f32 = cand_features.to(dtype=torch.float32)
            s32 = polar_stats.to(dtype=torch.float32)
            sph = self.w2(F.silu(self.w1(self.norm(f32)))).squeeze(-1)
            mlp_s = self.stat_mlp_out(F.silu(self.stat_mlp_in(s32))).squeeze(-1)
            g_bet = s32[..., 1]
            d_f = cand_depths.to(dtype=torch.float32).unsqueeze(0)
            # 局部树背包率失真先验: r_hat_u = ln(1 + 4^{-d_u} * SNR_bet(u))，平坦背景恒为 0
            area_w = torch.exp2(-2.0 * d_f)
            r_hat = torch.log1p(torch.expm1(g_bet.clamp(min=0.0)) * area_w)
            rd_prior = self.rd_prior_weight.to(dtype=torch.float32) * r_hat
            idx = (cand_depths - self.min_level).clamp(0, self.max_capacity - self.min_level)
            d_bias = self.depth_bias(idx).to(dtype=torch.float32).squeeze(-1).unsqueeze(0)
            return sph + mlp_s + rd_prior + d_bias


class UniformGridGenerator(nn.Module):
    """2 幂精确均匀网格生成器，复用 ``QuadtreeCandidateGrid`` 静态 buffer。"""

    def __init__(self, grid_level: int) -> None:
        super().__init__()
        if grid_level < 1:
            raise ValueError(f"grid_level must be >= 1, got {grid_level}")
        self.grid_level = grid_level
        self.grid = QuadtreeCandidateGrid(min_level=grid_level, max_capacity=grid_level)
        self.num_tokens = self.grid.num_candidates

    @property
    def norm_boxes(self) -> Tensor:
        return self.grid.norm_boxes

    @property
    def cx_cy(self) -> Tensor:
        return self.grid.cx_cy

    @property
    def depths(self) -> Tensor:
        return self.grid.depths

    @property
    def paths(self) -> Tensor:
        return self.grid.paths

    @property
    def d4_post_states(self) -> Tensor:
        return self.grid.d4_post_states

    @property
    def std_quads(self) -> Tensor:
        return self.grid.std_quads

    @property
    def hilbert_order(self) -> Tensor:
        return self.grid.hilbert_order

    @property
    def hilbert_rank(self) -> Tensor:
        return self.grid.hilbert_rank

    @property
    def root_id(self) -> Tensor:
        return self.grid.root_id


__all__ = [
    "QuadtreeCandidateGrid",
    "RegionScorer",
    "UniformGridGenerator",
    "build_riemann_projection_1d",
    "extract_riemann_pyramid_and_anova",
]
