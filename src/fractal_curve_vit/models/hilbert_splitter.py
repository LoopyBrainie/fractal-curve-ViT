"""Stage 2: 构造性严格四叉树划分（``K = 4 + 3m``）、Safeguarded Newton-IFT 与 ``STE-2c``。

核心流程（全热路径零 ``.item()`` / ``.tolist()`` / 图断裂，FP32 数值岛）：
1. 3 参数 2D ``D_4`` 对称 3×3 分数平滑核（``reflect`` 填充，零初始化 1D 参数 ``(3,)``）；
2. 自底向上幂等子树 ``LogMeanExp`` 回传（``TREE_DP_TAU = 0.25``）；
3. 解耦前置单位标准差 Logistic 探索噪声 ``noise_scale · (√3/π) · ln(U/(1-U))``
   与代数软符号 ``8x / sqrt(64 + x²)`` + FP32 条件对数概率链 ``ℓ_split``；
4. 6 步 Safeguarded Newton-Bisection + 无量纲 IFT ``autograd.Function``
   （合法域 ``0 < m_eff < N_active_eff``，边界 ``m_eff == 0`` / ``N_active_eff`` 纯张量短路）；
5. 单算子 Hilbert 排序选叶 ``SplitDecision``；
6. 无状态纯张量望远镜反事实切向桥接 ``attach_ste2c_counterfactual``。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from fractal_curve_vit.core.constants import (
    D4_SMOOTHER_KERNEL_PARAMS,
    D4_SMOOTHER_LOGIT_INIT,
    EPS,
    SPLITTER_NOISE_START,
    SPLITTER_TEMP_START,
    TREE_DP_TAU,
    TREE_ENVELOPE_TAU,
)
from fractal_curve_vit.models.quadtree_candidates import QuadtreeCandidateGrid

_LOGISTIC_UNIT_STD = math.sqrt(3.0) / math.pi


@dataclass(frozen=True)
class SplitDecision:
    """构造性四叉树划分输出契约（``UniformGridGenerator`` 与 ``HilbertOptimalSplitter`` 共用）。"""

    selected_idx: Tensor  # [B, K] int64
    leaf_depths: Tensor  # [B, K] int64 (-1 为 padding sentinel)
    p_split: Tensor  # [B, N_active] float32
    is_split: Tensor  # [B, N_active] bool
    l_split: Tensor  # [B, N_active] float32


class D4SymmetricSmoother2D(nn.Module):
    """跨层共享 2 参数 2D ``D_4`` 对称 3×3 分数平滑核（``replicate`` 填充，单位直流，``no_decay``）。

    参数化：``a_k = sigmoid(theta_k) / 16``（初值 ``theta_k = -4.0``），
    中心权 ``w_0 = 1 - 4*a_1 - 4*a_2 ≈ 0.991``，满足 ``∑K ≡ 1`` 且初始梯度非零。
    """

    def __init__(self) -> None:
        super().__init__()
        self.theta = nn.Parameter(
            torch.full(
                (D4_SMOOTHER_KERNEL_PARAMS,),
                D4_SMOOTHER_LOGIT_INIT,
                dtype=torch.float32,
            )
        )

    def _build_kernel(self, dtype: torch.dtype, device: torch.device) -> Tensor:
        a = torch.sigmoid(self.theta.to(device=device, dtype=dtype)) / 16.0
        a1, a2 = a.unbind(0)
        w0 = 1.0 - 4.0 * a1 - 4.0 * a2
        row0 = torch.stack((a2, a1, a2))
        row1 = torch.stack((a1, w0, a1))
        row2 = torch.stack((a2, a1, a2))
        return torch.stack((row0, row1, row2)).view(1, 1, 3, 3)

    def forward(self, internal_scores: Tensor, cand_grid: QuadtreeCandidateGrid) -> Tensor:
        """在每个内部节点 2D 规则网格（如 ``2×2, 4×4, 8×8``）上施加对称平滑。"""
        bsz = internal_scores.shape[0]
        kernel = self._build_kernel(internal_scores.dtype, internal_scores.device)
        chunks: list[Tensor] = []
        for offset, count, side in cand_grid.level_slices[:-1]:
            grid = internal_scores[:, offset : offset + count].view(bsz, 1, side, side)
            if side >= 2:
                padded = F.pad(grid, (1, 1, 1, 1), mode="replicate")
                smoothed = F.conv2d(padded, kernel)
            else:
                smoothed = grid * kernel[:, :, 1:2, 1:2]
            chunks.append(smoothed.reshape(bsz, count))
        if not chunks:
            return internal_scores
        return torch.cat(chunks, dim=1)


def _tree_log_mean_exp_backup(
    z_int: Tensor,
    cand_grid: QuadtreeCandidateGrid,
    tau_dp: float = TREE_DP_TAU,
) -> Tensor:
    """自底向上幂等子树 ``LogMeanExp`` 回传：``V(u) = τ · log((exp(z_u/τ) + ∑ exp(V(c)/τ)) / 5)``。"""
    n_int = cand_grid.num_internal
    if n_int == 0 or len(cand_grid.level_slices) < 2:
        return z_int

    log5 = math.log(5.0)
    # 按深度从深到浅逐层计算（仅内部节点 d = max_cap - 1 .. min_level）
    num_int_levels = len(cand_grid.level_slices) - 1
    v_by_level: dict[int, Tensor] = {}
    for li in range(num_int_levels - 1, -1, -1):
        offset, count, _ = cand_grid.level_slices[li]
        z_lv = z_int[:, offset : offset + count]
        if li == num_int_levels - 1:
            v_by_level[li] = z_lv
        else:
            c_offset, c_count, _ = cand_grid.level_slices[li + 1]
            # 子层每 4 个节点按 (gy, gx) 聚合到父层对应节点
            bsz = z_lv.shape[0]
            side = cand_grid.level_slices[li][2]
            c_side = cand_grid.level_slices[li + 1][2]
            v_child_grid = v_by_level[li + 1].view(bsz, c_side, c_side)
            # [B, side, 2, side, 2] -> [B, side, side, 4] -> [B, count, 4]
            c_groups = (
                v_child_grid.view(bsz, side, 2, side, 2)
                .permute(0, 1, 3, 2, 4)
                .reshape(bsz, count, 4)
            )
            stacked = torch.cat((z_lv.unsqueeze(-1), c_groups), dim=-1) / tau_dp
            v_by_level[li] = tau_dp * (torch.logsumexp(stacked, dim=-1) - log5)
    return torch.cat([v_by_level[li] for li in range(num_int_levels)], dim=1)


def _soft_min_prefix_envelope(
    v_bounded: Tensor,
    cand_grid: QuadtreeCandidateGrid,
    tau_env: float = TREE_ENVELOPE_TAU,
) -> Tensor:
    """FP32 差分 ``softplus`` 递推 Soft-Min 前缀包络（严格保证 ``ℓ_child <= ℓ_parent``）。

    ``out(c) = parent(c) - τ_env · softplus((parent(c) - local(c)) / τ_env)``
    在 ``float32`` 下消除朴素 ``-τ·logsumexp(-V/τ)`` 的 ``+1 ULP`` 越界。
    """
    if len(cand_grid.level_slices) <= 2:
        return v_bounded

    inv_tau = 1.0 / max(float(tau_env), EPS)
    num_int_levels = len(cand_grid.level_slices) - 1
    out_by_level: dict[int, Tensor] = {}
    for li in range(num_int_levels):
        offset, count, _ = cand_grid.level_slices[li]
        local = v_bounded[:, offset : offset + count]
        if li == 0:
            out_by_level[li] = local
        else:
            p_offset = cand_grid.level_slices[li - 1][0]
            p_idx = cand_grid.internal_parent_idx[offset : offset + count] - p_offset
            parent_l = out_by_level[li - 1].gather(
                1, p_idx.unsqueeze(0).expand(local.shape[0], -1)
            )
            out_by_level[li] = parent_l - tau_env * F.softplus((parent_l - local) * inv_tau)
    return torch.cat([out_by_level[li] for li in range(num_int_levels)], dim=1)


class _SafeguardedNewtonBisectionIFT(torch.autograd.Function):
    """6 步 Safeguarded Newton-Bisection 前向 + 无量纲隐函数微分（IFT）反向。"""

    @staticmethod
    def forward(
        ctx,
        l_split: Tensor,
        m_eff: Tensor,
        active_mask: Tensor,
        tau: Tensor,
    ) -> Tensor:
        # 严格 FP32 计算
        l32 = l_split.to(dtype=torch.float32)
        tau_safe = tau.to(device=l32.device, dtype=torch.float32).clamp(min=EPS)
        active_f = active_mask.to(device=l32.device, dtype=torch.float32)
        while active_f.ndim < l32.ndim:
            active_f = active_f.unsqueeze(0)
        active_b = active_f > 0.5
        n_active_eff = active_f.sum(dim=-1, keepdim=True)  # [B, 1] or [1, 1]

        bsz, n_int = l32.shape
        m_t = m_eff.to(device=l32.device, dtype=torch.float32)
        if m_t.ndim == 0:
            m_t = m_t.view(1, 1).expand(bsz, 1)
        elif m_t.ndim == 1:
            m_t = m_t.unsqueeze(-1).expand(bsz, 1)
        m_clamped = m_t.clamp(min=0.0)
        m_clamped = torch.minimum(m_clamped, n_active_eff)

        is_zero = m_clamped <= 0.0
        is_full = m_clamped >= n_active_eff
        is_interior = (~is_zero) & (~is_full)

        # 内部域安全目标 m_safe ∈ [1, max(1, N_active_eff - 1)]
        m_safe = m_clamped.clamp(min=1.0)
        m_safe = torch.minimum(m_safe, (n_active_eff - 1.0).clamp(min=1.0))

        # 初始括号 [min(ℓ) - 10·tau, max(ℓ) + 10·tau]（仅考虑活跃节点）
        l_for_min = torch.where(active_b, l32, torch.full_like(l32, float("inf")))
        l_for_max = torch.where(active_b, l32, torch.full_like(l32, float("-inf")))
        # 对全无效边界防 inf
        has_active = active_b.any(dim=-1, keepdim=True)
        l_min = torch.where(
            has_active, l_for_min.min(dim=-1, keepdim=True).values, torch.zeros_like(m_safe)
        )
        l_max = torch.where(
            has_active, l_for_max.max(dim=-1, keepdim=True).values, torch.zeros_like(m_safe)
        )
        lo = l_min - 10.0 * tau_safe
        hi = l_max + 10.0 * tau_safe

        # 中点热启动 λ_0 = 0.5 * (ℓ_(m_eff) + ℓ_(m_eff+1))
        l_masked_sort = torch.where(active_b, l32, torch.full_like(l32, -1e9))
        sorted_l, _ = torch.sort(l_masked_sort, dim=-1, descending=True)
        idx_lo = (m_safe.to(torch.long) - 1).clamp(0, max(0, n_int - 1))
        idx_hi = m_safe.to(torch.long).clamp(0, max(0, n_int - 1))
        lam = 0.5 * (sorted_l.gather(1, idx_lo) + sorted_l.gather(1, idx_hi))
        lam = lam.clamp(min=lo, max=hi)

        inv_tau = 1.0 / tau_safe
        for _ in range(6):
            p = torch.sigmoid((l32 - lam) * inv_tau) * active_f
            f_val = p.sum(dim=-1, keepdim=True) - m_safe
            # 更新夹逼区间（严格 < 0 避免 f_val == 0 时破坏不动点）
            lo = torch.where(f_val > 0.0, lam, lo)
            hi = torch.where(f_val < 0.0, lam, hi)
            # Newton 步（df/dλ = -∑ p(1-p)/τ）与无魔数 IEEE-754 亚 ULP 不动点检测
            w = (p * (1.0 - p)) * active_f
            w_sum = w.sum(dim=-1, keepdim=True)
            denom = w_sum.clamp(min=EPS)
            lam_newton = lam + (f_val * tau_safe) / denom
            mid = 0.5 * (lo + hi)
            in_bracket = (lam_newton > lo) & (lam_newton < hi)
            stalled = (f_val == 0.0) | ((lam_newton == lam) & (w_sum > EPS))
            lam = torch.where(stalled, lam, torch.where(in_bracket, lam_newton, mid))

        p_int = torch.sigmoid((l32 - lam) * inv_tau) * active_f
        p_out = torch.where(is_zero, torch.zeros_like(p_int), p_int)
        p_out = torch.where(is_full, active_f, p_out)

        ctx.save_for_backward(p_out, active_f, is_interior.to(dtype=torch.float32))
        return p_out

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        p_out, active_f, interior_f = ctx.saved_tensors
        g32 = grad_output.to(dtype=torch.float32)
        w = (p_out * (1.0 - p_out)) * active_f
        denom = w.sum(dim=-1, keepdim=True).clamp(min=EPS)
        weighted_mean = (w * g32).sum(dim=-1, keepdim=True) / denom
        grad_l = w * (g32 - weighted_mean) * interior_f
        return grad_l.to(dtype=grad_output.dtype), None, None, None


class HilbertOptimalSplitter(nn.Module):
    """构造性严格四叉树划分器（``K = 4 + 3m``）。"""

    def __init__(self, k: int, m_budget: int | None = None) -> None:
        super().__init__()
        if (k - 4) % 3 != 0:
            raise ValueError(f"HilbertOptimalSplitter requires (k - 4) % 3 == 0, got k={k}")
        self.k = k
        self.m_budget = (k - 4) // 3 if m_budget is None else m_budget
        self.smoother = D4SymmetricSmoother2D()
        self.register_buffer(
            "newton_tau",
            torch.tensor(SPLITTER_TEMP_START, dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "noise_scale",
            torch.tensor(SPLITTER_NOISE_START, dtype=torch.float32),
            persistent=True,
        )

    def set_schedule(
        self,
        newton_tau: float | Tensor,
        noise_scale: float | Tensor,
    ) -> None:
        """就地更新退火 buffer（零图断裂）。"""
        with torch.no_grad():
            self.newton_tau.copy_(
                torch.as_tensor(newton_tau, device=self.newton_tau.device, dtype=torch.float32)
            )
            self.noise_scale.copy_(
                torch.as_tensor(noise_scale, device=self.noise_scale.device, dtype=torch.float32)
            )

    def forward(
        self,
        raw_scores: Tensor,
        cand_grid: QuadtreeCandidateGrid,
        active_internal_mask: Tensor | None = None,
        m_eff: Tensor | int | None = None,
    ) -> SplitDecision:
        """执行严格四叉树划分并返回 Hilbert 升序 ``SplitDecision``。"""
        bsz = raw_scores.shape[0]
        device = raw_scores.device
        n_cand = cand_grid.num_candidates
        n_int = cand_grid.num_internal

        if active_internal_mask is None:
            active_mask = torch.ones(n_int, device=device, dtype=torch.bool)
        else:
            active_mask = active_internal_mask.to(device=device, dtype=torch.bool)

        n_active_eff = active_mask.to(torch.long).sum()
        if m_eff is None:
            m_t = torch.tensor(self.m_budget, device=device, dtype=torch.long)
        else:
            m_t = torch.as_tensor(m_eff, device=device, dtype=torch.long)
        m_t = m_t.clamp(min=0)
        m_t = torch.minimum(m_t, n_active_eff)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            z_int = raw_scores[:, :n_int].to(dtype=torch.float32)
            # 1. 2D D4 对称 3×3 分数平滑
            z_smooth = self.smoother(z_int, cand_grid)
            # 2. 2 步幂等子树 LogMeanExp 回传
            v_int = _tree_log_mean_exp_backup(z_smooth, cand_grid, tau_dp=TREE_DP_TAU)
            # 3. 解耦前置单位标准差 Logistic 探索噪声（仅训练态注入）
            if self.training:
                u = torch.rand_like(v_int).clamp(min=EPS, max=1.0 - EPS)
                logistic_noise = _LOGISTIC_UNIT_STD * torch.log(u / (1.0 - u))
                x_u = v_int + self.noise_scale.to(device=device, dtype=torch.float32) * logistic_noise
            else:
                x_u = v_int
            # 4. 保序限幅软符号 + FP32 差分 softplus Soft-Min 前缀包络
            v_bounded = (8.0 * x_u) / torch.sqrt(64.0 + x_u.square())
            l_split = _soft_min_prefix_envelope(
                v_bounded, cand_grid, tau_env=TREE_ENVELOPE_TAU
            )
            # 5. 6 步 Safeguarded Newton-Bisection + 无量纲 IFT
            p_split = _SafeguardedNewtonBisectionIFT.apply(
                l_split, m_t, active_mask, self.newton_tau
            )

            # 6. 硬树 top-m_eff（由严格单调 l_split 构造性保证前缀闭合）
            active_b = active_mask.unsqueeze(0).expand(bsz, -1)
            sort_keys = torch.where(active_b, l_split, torch.full_like(l_split, -1e9))
            order = torch.argsort(sort_keys, dim=-1, descending=True, stable=True)
            ranks = torch.empty_like(order)
            ar = torch.arange(n_int, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
            ranks.scatter_(1, order, ar)
            is_split = (ranks < m_t.view(1, 1)) & active_b

        # 7. 叶子掩码与单算子 Hilbert 排序选叶
        is_split_all = torch.zeros(bsz, n_cand, device=device, dtype=torch.bool)
        is_split_all[:, :n_int] = is_split

        cand_depths = cand_grid.depths
        is_min_level = (cand_depths == cand_grid.min_level).unsqueeze(0).expand(bsz, -1)
        safe_parent = cand_grid.parent_idx.clamp(min=0).unsqueeze(0).expand(bsz, -1)
        parent_split = is_split_all.gather(1, safe_parent)
        is_leaf = (~is_split_all) & (is_min_level | parent_split)

        h_rank = cand_grid.hilbert_rank.unsqueeze(0).expand(bsz, -1)
        leaf_keys = torch.where(
            is_leaf,
            n_cand - h_rank,
            torch.full_like(h_rank, -1),
        )
        # 取 top K 叶子（有效数 K_eff = 4 + 3*m_eff <= K；余槽 leaf_depths 置 -1）
        top_vals, selected_idx = torch.topk(leaf_keys, self.k, dim=-1, sorted=True)
        valid_leaf = top_vals >= 0
        raw_depths = cand_depths.unsqueeze(0).expand(bsz, -1).gather(1, selected_idx)
        leaf_depths = torch.where(valid_leaf, raw_depths, torch.full_like(raw_depths, -1))

        return SplitDecision(
            selected_idx=selected_idx,
            leaf_depths=leaf_depths,
            p_split=p_split,
            is_split=is_split,
            l_split=l_split,
        )


def _spherical_agg(children: Tensor, weights: Tensor) -> Tensor:
    """对称 ``+EPS`` 保半径球面聚合（``children: [B, N, 4, D]``, ``weights: [B, N, 4]``）。

    ``SphericalAgg({y_q}, w) = (y_bar / sqrt(mean(y_bar^2) + EPS)) * sum(w_q * sqrt(mean(y_q^2) + EPS))``
    """
    w = weights.unsqueeze(-1)
    y_bar = (w * children).sum(dim=2)
    r_children = torch.sqrt(children.square().mean(dim=-1, keepdim=True) + EPS)
    r_target = (w * r_children).sum(dim=2)
    inv_r_bar = torch.rsqrt(y_bar.square().mean(dim=-1, keepdim=True) + EPS)
    return (y_bar * inv_r_bar) * r_target


def attach_ste2c_counterfactual(
    x_all: Tensor,
    decision: SplitDecision,
    w_ch: Tensor,
    cand_grid: QuadtreeCandidateGrid,
    *,
    scale_by_leaf_count: bool = False,
) -> Tensor:
    """前沿解耦保半径球面 ``STE-2c`` 望远镜反事实切向桥接（仅在 ``[B, K]`` 入选叶求导）。

    - ``with torch.no_grad():`` 内用 ``w_ch``（``probe_child_weights``）做保半径球面聚合，
      同时计算虚拟前瞻 ``phi_int [B, N_int, D]`` 与已实现分裂子树聚合 ``x_real_all [B, N_cand, D]``；
    - 脱离 ``no_grad`` 后仅在 ``[B, K]`` 入选叶子的未分裂前沿项与祖先跳上聚集切向残差；
    - ``scale_by_leaf_count=True`` 时（仅 ``pool == "cls" and not use_attn_measure_bias``）
      按 ``leaf_count_int[pa]`` 归一化祖先跳梯度，``pool == "measure"`` 时保持鞅面积守恒不除叶数。
    """
    bsz, _, dim = x_all.shape
    n_cand = cand_grid.num_candidates
    n_int = cand_grid.num_internal
    device = x_all.device
    dtype = x_all.dtype

    num_levels = len(cand_grid.level_slices)
    sel_idx = decision.selected_idx  # [B, K]
    sel_idx_exp = sel_idx.unsqueeze(-1).expand(-1, -1, dim)
    x_leaves = x_all.gather(1, sel_idx_exp)
    valid_leaf = (decision.leaf_depths >= 1).to(dtype=dtype).unsqueeze(-1)

    if n_int == 0:
        return x_leaves * valid_leaf

    with torch.no_grad():
        x_det32 = x_all.detach().to(dtype=torch.float32)
        w32 = w_ch.detach().to(device=device, dtype=torch.float32)
        is_split_det = decision.is_split.detach()  # [B, N_int]

        # 1. 自底向上计算虚拟前瞻 phi_int、已实现聚合 x_real_all 与活跃叶计数 leaf_count_int
        phi_by_level: dict[int, Tensor] = {}
        x_real_by_level: dict[int, Tensor] = {}
        lc_by_level: dict[int, Tensor] = {}

        last_off, last_cnt, _ = cand_grid.level_slices[-1]
        x_last = x_det32[:, last_off : last_off + last_cnt]
        phi_by_level[num_levels - 1] = x_last
        x_real_by_level[num_levels - 1] = x_last
        lc_by_level[num_levels - 1] = torch.ones(
            bsz, last_cnt, device=device, dtype=torch.float32
        )

        for li in range(num_levels - 2, -1, -1):
            off, cnt, _ = cand_grid.level_slices[li]
            c_off, _, _ = cand_grid.level_slices[li + 1]
            c_local = cand_grid.child_idx[off : off + cnt] - c_off  # [cnt, 4]
            w_lv = w32[:, off : off + cnt]  # [B, cnt, 4]

            phi_children = phi_by_level[li + 1][:, c_local]  # [B, cnt, 4, D]
            phi_lv = _spherical_agg(phi_children, w_lv)
            phi_by_level[li] = phi_lv

            x_real_children = x_real_by_level[li + 1][:, c_local]
            x_real_agg = _spherical_agg(x_real_children, w_lv)
            split_lv = is_split_det[:, off : off + cnt].unsqueeze(-1)
            x_self_lv = x_det32[:, off : off + cnt]
            x_real_by_level[li] = torch.where(split_lv, x_real_agg, x_self_lv)

            if scale_by_leaf_count:
                lc_children = lc_by_level[li + 1][:, c_local]  # [B, cnt, 4]
                lc_sum = lc_children.sum(dim=-1)
                lc_by_level[li] = torch.where(
                    is_split_det[:, off : off + cnt],
                    lc_sum.clamp(min=1.0),
                    torch.ones_like(lc_sum),
                )

        phi_int = torch.cat(
            [phi_by_level[li] for li in range(num_levels - 1)], dim=1
        )  # [B, N_int, D]
        x_real_all = torch.cat(
            [x_real_by_level[li] for li in range(num_levels)], dim=1
        )  # [B, N_cand, D]
        x_det_int = x_det32[:, :n_int]
        diff_self_int = phi_int - x_det_int  # [B, N_int, D]

        leaf_count_int = (
            torch.cat([lc_by_level[li] for li in range(num_levels - 1)], dim=1).clamp(min=1.0)
            if scale_by_leaf_count
            else None
        )

    # 2. 脱离 no_grad，仅在 [B, K] 入选叶子及其祖先链上聚集 STE-2c 切向增量
    delta_p = (decision.p_split - decision.p_split.detach()).to(dtype=torch.float32)  # [B, N_int]
    is_valid_leaf_b = decision.leaf_depths >= 1  # [B, K]

    # (a) 未分裂前沿内部叶自身项: 1[0 <= v < n_int] * δp_v * (Φ_v - x_v).detach()
    is_internal = (sel_idx < n_int) & is_valid_leaf_b
    sel_int_safe = sel_idx.clamp(max=n_int - 1)
    dp_self = delta_p.gather(1, sel_int_safe).unsqueeze(-1)  # [B, K, 1]
    diff_self = diff_self_int.gather(
        1, sel_int_safe.unsqueeze(-1).expand(-1, -1, dim)
    )
    delta_leaves = torch.where(
        is_internal.unsqueeze(-1),
        dp_self * diff_self,
        torch.zeros_like(diff_self),
    )

    # (b) 已分裂祖先跳: 严格做 valid = active_hop & (pa >= 0) 与 pa.clamp(min=0) 掩码安全回溯
    parent_idx = cand_grid.parent_idx  # [N_cand] (-1 for d=min_level)
    cur = sel_idx
    active_hop = is_valid_leaf_b
    for _ in range(num_levels - 1):
        pa = parent_idx[cur]  # [B, K]
        valid = active_hop & (pa >= 0)
        pa_safe = pa.clamp(min=0)  # 保证 gather / 索引无负数
        pa_exp = pa_safe.unsqueeze(-1).expand(-1, -1, dim)
        cur_exp = cur.unsqueeze(-1).expand(-1, -1, dim)

        dp_pa = delta_p.gather(1, pa_safe).unsqueeze(-1)  # [B, K, 1]
        x_real_cur = x_real_all.gather(1, cur_exp)  # [B, K, D]
        x_det_pa = x_det_int.gather(1, pa_exp)  # [B, K, D]
        hop = dp_pa * (x_real_cur - x_det_pa)
        if leaf_count_int is not None:
            lc_pa = leaf_count_int.gather(1, pa_safe).unsqueeze(-1)
            hop = hop / lc_pa
        delta_leaves = delta_leaves + torch.where(
            valid.unsqueeze(-1), hop, torch.zeros_like(hop)
        )
        cur = pa_safe
        active_hop = valid

    return (x_leaves + delta_leaves.to(dtype=dtype)) * valid_leaf


__all__ = [
    "D4SymmetricSmoother2D",
    "HilbertOptimalSplitter",
    "SplitDecision",
    "attach_ste2c_counterfactual",
]
