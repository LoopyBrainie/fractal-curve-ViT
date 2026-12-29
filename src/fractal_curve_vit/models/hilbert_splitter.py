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
    EPS,
    SPLITTER_NOISE_START,
    SPLITTER_TEMP_START,
    TREE_DP_TAU,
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
    """跨层共享 3 参数 2D ``D_4`` 对称 3×3 分数平滑核（``ndim < 2`` 自动入 ``no_decay``）。"""

    def __init__(self) -> None:
        super().__init__()
        self.delta_w = nn.Parameter(
            torch.zeros(D4_SMOOTHER_KERNEL_PARAMS, dtype=torch.float32)
        )

    def _build_kernel(self, dtype: torch.dtype, device: torch.device) -> Tensor:
        dw0, dw1, dw2 = self.delta_w.to(device=device, dtype=dtype).unbind(0)
        one = torch.ones_like(dw0)
        row0 = torch.stack((dw2, dw1, dw2))
        row1 = torch.stack((dw1, one + dw0, dw1))
        row2 = torch.stack((dw2, dw1, dw2))
        return torch.stack((row0, row1, row2)).view(1, 1, 3, 3)

    def forward(self, internal_scores: Tensor, cand_grid: QuadtreeCandidateGrid) -> Tensor:
        """在每个内部节点 2D 规则网格（如 ``2×2, 4×4, 8×8``）上施加对称平滑。"""
        bsz = internal_scores.shape[0]
        kernel = self._build_kernel(internal_scores.dtype, internal_scores.device)
        chunks: list[Tensor] = []
        for offset, count, side in cand_grid.level_slices[:-1]:
            grid = internal_scores[:, offset : offset + count].view(bsz, 1, side, side)
            if side >= 2:
                padded = F.pad(grid, (1, 1, 1, 1), mode="reflect")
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


def _conditional_log_chain(
    z_tilde: Tensor,
    cand_grid: QuadtreeCandidateGrid,
) -> Tensor:
    """FP32 条件对数概率链：``ℓ_split(u) = ∑_{a ⪯ u} -softplus(-z_tilde(a))``。"""
    step_log_p = -F.softplus(-z_tilde)
    if len(cand_grid.level_slices) <= 2:
        return step_log_p

    num_int_levels = len(cand_grid.level_slices) - 1
    out_by_level: dict[int, Tensor] = {}
    for li in range(num_int_levels):
        offset, count, _ = cand_grid.level_slices[li]
        local = step_log_p[:, offset : offset + count]
        if li == 0:
            out_by_level[li] = local
        else:
            p_offset = cand_grid.level_slices[li - 1][0]
            p_idx = cand_grid.internal_parent_idx[offset : offset + count] - p_offset
            parent_l = out_by_level[li - 1].gather(
                1, p_idx.unsqueeze(0).expand(local.shape[0], -1)
            )
            out_by_level[li] = parent_l + local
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
            # 更新夹逼区间
            lo = torch.where(f_val > 0.0, lam, lo)
            hi = torch.where(f_val <= 0.0, lam, hi)
            # Newton 步（df/dλ = -∑ p(1-p)/τ）
            w = (p * (1.0 - p)) * active_f
            denom = w.sum(dim=-1, keepdim=True).clamp(min=EPS)
            lam_newton = lam + (f_val * tau_safe) / denom
            mid = 0.5 * (lo + hi)
            in_bracket = (lam_newton > lo) & (lam_newton < hi)
            lam = torch.where(in_bracket, lam_newton, mid)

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
            # 4. 代数软符号 + FP32 条件对数概率链
            z_tilde = (8.0 * x_u) / torch.sqrt(64.0 + x_u.square())
            l_split = _conditional_log_chain(z_tilde, cand_grid)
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


def attach_ste2c_counterfactual(
    x_all: Tensor,
    decision: SplitDecision,
    w_ch: Tensor,
    cand_grid: QuadtreeCandidateGrid,
) -> Tensor:
    """多跳望远镜反事实切向桥接 ``STE-2c``（纯张量无状态，前向零扰动）。

    自底向上虚拟聚合：
        ``d = L_cand``: ``Φ_v = x_v.detach()``
        ``d = L_cand - 1 .. 1``: ``Φ_u = ∑_{q=0}^3 w_{u,q} Φ_{c_q(u)}``

    入选叶 ``v``（深度 ``d_v``，祖先链 ``a_1, ..., a_{d_v-1}``，记 ``a_{d_v} := v``，
    ``δp_u := p_split(u) - p_split(u).detach()``）：
        ``x_tilde[v] = x_v + ∑_{k=1}^{d_v-1} δp_{a_k(v)} · (Φ_{a_{k+1}(v)} - x_{a_k(v)}).detach()``
        ``             + 1[d_v < L_cand] · δp_v · (Φ_v - x_v).detach()``
    """
    bsz, _, dim = x_all.shape
    n_int = cand_grid.num_internal
    device = x_all.device
    dtype = x_all.dtype

    x_det = x_all.detach()
    w32 = w_ch.detach().to(device=device, dtype=torch.float32)

    # 1. 自底向上计算 Φ_u（保存在 FP32 以保证差分数值稳定）
    num_levels = len(cand_grid.level_slices)
    phi_by_level: dict[int, Tensor] = {}
    last_off, last_cnt, _ = cand_grid.level_slices[-1]
    phi_by_level[num_levels - 1] = x_det[:, last_off : last_off + last_cnt].to(torch.float32)

    for li in range(num_levels - 2, -1, -1):
        off, cnt, _ = cand_grid.level_slices[li]
        c_off, _, _ = cand_grid.level_slices[li + 1]
        c_local = cand_grid.child_idx[off : off + cnt] - c_off  # [cnt, 4]
        phi_child_lv = phi_by_level[li + 1]  # [B, c_cnt, D]
        phi_children = phi_child_lv[:, c_local]  # [B, cnt, 4, D]
        w_lv = w32[:, off : off + cnt].unsqueeze(-1)  # [B, cnt, 4, 1]
        phi_by_level[li] = (w_lv * phi_children).sum(dim=2)

    phi_all = torch.cat([phi_by_level[li] for li in range(num_levels)], dim=1)  # [B, N_cand, D]

    # 2. 对全节点构造望远镜反事实增量 delta_x（纯张量逐层传播，≤ 3 跳）
    delta_p = (decision.p_split - decision.p_split.detach()).to(dtype=torch.float32)  # [B, N_int]
    acc_by_level: dict[int, Tensor] = {}
    for li in range(num_levels):
        off, cnt, _ = cand_grid.level_slices[li]
        if li == 0:
            # d_v = 1: 无祖先求和项
            acc_by_level[li] = x_all.new_zeros(bsz, cnt, dim, dtype=torch.float32)
        else:
            p_off = cand_grid.level_slices[li - 1][0]
            p_global = cand_grid.parent_idx[off : off + cnt]  # [cnt]
            p_local = p_global - p_off
            # 继承父节点的祖先累计项
            parent_acc = acc_by_level[li - 1][:, p_local]
            # 叠加父节点这一跳：δp_{parent} * (Φ_{node} - x_{parent}).detach()
            dp_parent = delta_p[:, p_global].unsqueeze(-1)  # [B, cnt, 1]
            diff_parent = (phi_all[:, off : off + cnt] - x_det[:, p_global].to(torch.float32))
            acc_by_level[li] = parent_acc + dp_parent * diff_parent

    # 3. 叠加自身项：1[d_v < L_cand] * δp_v * (Φ_v - x_v).detach()
    delta_chunks: list[Tensor] = []
    for li in range(num_levels):
        off, cnt, _ = cand_grid.level_slices[li]
        if li < num_levels - 1:
            dp_self = delta_p[:, off : off + cnt].unsqueeze(-1)
            diff_self = phi_all[:, off : off + cnt] - x_det[:, off : off + cnt].to(torch.float32)
            delta_chunks.append(acc_by_level[li] + dp_self * diff_self)
        else:
            delta_chunks.append(acc_by_level[li])

    delta_all = torch.cat(delta_chunks, dim=1).to(dtype=dtype)

    # 4. 聚集到入选叶子并保持 padding 槽位为 0
    sel_idx = decision.selected_idx.unsqueeze(-1).expand(-1, -1, dim)
    x_leaves = x_all.gather(1, sel_idx)
    delta_leaves = delta_all.gather(1, sel_idx)
    valid = (decision.leaf_depths >= 1).to(dtype=dtype).unsqueeze(-1)
    return (x_leaves + delta_leaves) * valid


__all__ = [
    "D4SymmetricSmoother2D",
    "HilbertOptimalSplitter",
    "SplitDecision",
    "attach_ste2c_counterfactual",
]
