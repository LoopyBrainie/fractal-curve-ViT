"""可选的 Hilbert-ordered 1.5-entmax splitter。# ABLATION ONLY

默认路径仍是 H1SS。本模块只在调用方显式导入时使用。
入口 logits 钳到 [-LOGIT_CLAMP_BOUND, LOGIT_CLAMP_BOUND]。
``depth < 0`` 是 padding sentinel，结合可选 ``valid_mask`` 共同屏蔽无效候选。
"""

from __future__ import annotations

import torch
from torch import nn
from torch.autograd import Function

from fractal_curve_vit.core.constants import (
    ATTENTION_MASK_FILL,
    ENTMAX_DENOM_EPS,
    LOGIT_CLAMP_BOUND,
)
from fractal_curve_vit.models.fractal_path import compact_valid_order


class _EntmaxGradFirewall(Function):
    """无条件梯度防火墙（Discovery 计数 + Robust 钳制），兼容 torch.compile。"""

    @staticmethod
    def forward(ctx, scores: torch.Tensor, counter: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.counter = counter
        return scores.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        ctx.counter.add_((~torch.isfinite(grad_output)).to(dtype=ctx.counter.dtype).sum())
        safe = torch.nan_to_num(
            grad_output, nan=0.0, posinf=LOGIT_CLAMP_BOUND, neginf=-LOGIT_CLAMP_BOUND
        ).clamp(-LOGIT_CLAMP_BOUND, LOGIT_CLAMP_BOUND)
        return safe, None


def _entmax15_tau(
    scaled: torch.Tensor,
    dim: int,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """由降序前缀矩给出每个向量的最优阈值；可选 ``valid_mask`` 隔离无效槽位。"""
    length = scaled.size(dim)
    rho = torch.arange(1, length + 1, device=scaled.device, dtype=scaled.dtype)
    shape = [1] * scaled.dim()
    shape[dim] = length
    rho = rho.view(shape)
    if valid_mask is None:
        ordered = torch.sort(scaled, dim=dim, descending=True).values
        mean = ordered.cumsum(dim) / rho
        second = ordered.square().cumsum(dim) / rho
        variance_term = rho * (second - mean.square())
        delta = ((1 - variance_term) / rho).clamp(min=0)
        tau = mean - delta.sqrt()
        support = (tau <= ordered).sum(dim=dim, keepdim=True)
        index = (support - 1).clamp(min=0)
        return tau.gather(dim, index)

    scaled_for_sort = torch.where(
        valid_mask, scaled, torch.full_like(scaled, ATTENTION_MASK_FILL)
    )
    ordered = torch.sort(scaled_for_sort, dim=dim, descending=True).values
    n_valid = valid_mask.to(dtype=torch.long).sum(dim=dim, keepdim=True)
    is_valid_sorted = rho <= n_valid.to(dtype=rho.dtype)
    ordered_clean = torch.where(is_valid_sorted, ordered, torch.zeros_like(ordered))
    mean = ordered_clean.cumsum(dim) / rho
    second = ordered_clean.square().cumsum(dim) / rho
    variance_term = rho * (second - mean.square())
    delta = ((1 - variance_term) / rho).clamp(min=0)
    tau = mean - delta.sqrt()
    support = ((tau <= ordered) & is_valid_sorted).sum(dim=dim, keepdim=True)
    index = (support - 1).clamp(min=0)
    return tau.gather(dim, index)


class _Entmax15(Function):
    """精确 1.5-entmax。反向在 FP32 下执行分母钳制与 Tsallis 雅可比后回转原 dtype。"""

    @staticmethod
    def forward(
        ctx,
        logits: torch.Tensor,
        dim: int,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:  # type: ignore[override]
        ctx.dim = dim
        clamped = logits.clamp(-LOGIT_CLAMP_BOUND, LOGIT_CLAMP_BOUND)
        if valid_mask is None:
            centered = clamped - clamped.amax(dim=dim, keepdim=True)
            scaled = centered / 2
            tau = _entmax15_tau(scaled, dim)
            output = (scaled - tau).clamp(min=0).square()
        else:
            mask = valid_mask.to(device=logits.device, dtype=torch.bool)
            valid_f = mask.to(dtype=clamped.dtype)
            valid_for_max = torch.where(mask, clamped, torch.full_like(clamped, ATTENTION_MASK_FILL))
            centered = (clamped - valid_for_max.amax(dim=dim, keepdim=True)) * valid_f
            scaled = centered / 2
            tau = _entmax15_tau(scaled, dim, valid_mask=mask)
            output = torch.where(mask, (scaled - tau).clamp(min=0).square(), torch.zeros_like(scaled))
        ctx.save_for_backward(output)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        (output,) = ctx.saved_tensors
        out_fp32 = output.to(dtype=torch.float32)
        grad_fp32 = grad_output.to(dtype=torch.float32)
        gppr = out_fp32.sqrt()
        grad = grad_fp32 * gppr
        denom = gppr.sum(dim=ctx.dim, keepdim=True).clamp(min=ENTMAX_DENOM_EPS)
        correction = grad.sum(dim=ctx.dim, keepdim=True) / denom
        result = grad - correction * gppr
        return result.to(dtype=grad_output.dtype), None, None


def entmax_1_5(
    logits: torch.Tensor,
    dim: int = -1,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """把 logits 映成单纯形上的 1.5-entmax。``dim`` 是归一化维；可选 ``valid_mask`` 隔离无效槽位。"""
    if dim < 0:
        dim += logits.dim()
    mask = None
    if valid_mask is not None:
        mask = valid_mask.to(device=logits.device, dtype=torch.bool)
        if mask.ndim == logits.ndim - 1 and dim != logits.ndim - 1:
            mask = mask.unsqueeze(-1)
        mask = mask.expand_as(logits)
    return _Entmax15.apply(logits, dim, mask)


class HilbertLocalComplexity(nn.Module):
    """Hilbert 序上的深度可分离 Conv1d。默认核是恒等，只混合曲线邻居。"""

    def __init__(self, dim: int, kernel_size: int = 5) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        self.depthwise = nn.Conv1d(
            dim,
            dim,
            kernel_size,
            padding=kernel_size // 2,
            groups=dim,
            bias=False,
        )
        self.pointwise = nn.Conv1d(dim, dim, 1, bias=False)
        nn.init.zeros_(self.depthwise.weight)
        with torch.no_grad():
            self.depthwise.weight[:, 0, kernel_size // 2] = 1
            eye = torch.eye(dim, dtype=self.pointwise.weight.dtype)
            self.pointwise.weight.copy_(eye.unsqueeze(-1))

    def forward(
        self,
        features: torch.Tensor,
        hilbert_order: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, length, dim = features.shape
        order = hilbert_order if hilbert_order.ndim == 2 else hilbert_order.expand(batch, -1)
        if valid_mask is None:
            index = order.unsqueeze(-1).expand(batch, length, dim)
            ordered = features.gather(1, index).transpose(1, 2)
            mixed = self.pointwise(self.depthwise(ordered)).transpose(1, 2)
            restored = torch.empty_like(mixed)
            restored.scatter_(1, index, mixed)
            return restored

        mask = valid_mask.to(device=features.device, dtype=torch.bool)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        mask = mask.expand(batch, length)
        valid_ordered = mask.gather(1, order)
        pos = torch.arange(length, device=features.device, dtype=torch.long).expand(batch, length)
        compact_pos = compact_valid_order(pos, valid_ordered)
        compact_order = order.gather(1, compact_pos)
        valid_compact_f = mask.gather(1, compact_order).to(dtype=features.dtype).unsqueeze(-1)
        index = compact_order.unsqueeze(-1).expand(batch, length, dim)
        ordered = (features.gather(1, index) * valid_compact_f).transpose(1, 2)
        mixed = self.pointwise(self.depthwise(ordered)).transpose(1, 2) * valid_compact_f
        restored = torch.zeros_like(mixed)
        restored.scatter_(1, index, mixed)
        return restored


class HilbertOrderedEntmaxSplitter(nn.Module):
    """投影与 Hilbert 复杂度相加后做 1.5-entmax，再取 top-k。"""

    def __init__(self, dim: int, enable_grad_firewall: bool = False) -> None:
        super().__init__()
        self.enable_grad_firewall = enable_grad_firewall
        self.feature_proj = nn.Linear(dim, dim, bias=False)
        self.complexity = HilbertLocalComplexity(dim)
        self.register_buffer("nonfinite_grad_count", torch.zeros((), dtype=torch.long))

    def _combine_valid_mask(
        self,
        depths: torch.Tensor,
        scores: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        valid = depths >= 0
        if valid_mask is not None:
            vm = valid_mask.to(device=scores.device, dtype=torch.bool)
            if vm.ndim == 1 and valid.ndim == 2:
                vm = vm.unsqueeze(0)
            valid = valid & vm
        return valid.expand_as(scores)

    def select_topk_ste_with_probs(
        self,
        features: torch.Tensor,
        hilbert_order: torch.Tensor,
        depths: torch.Tensor,
        k: int,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 4 元组 ``(mask_ste, selected, soft_probs, raw_scores)``（无 Gumbel 噪声）。"""
        valid = self._combine_valid_mask(depths, features[..., 0], valid_mask)
        combined = self.feature_proj(features) + self.complexity(
            features, hilbert_order, valid_mask=valid
        )
        raw_scores = combined.mean(dim=-1)
        dense = entmax_1_5(combined, dim=1, valid_mask=valid)
        scores = dense.mean(dim=-1)
        if self.enable_grad_firewall:
            scores = _EntmaxGradFirewall.apply(scores, self.nonfinite_grad_count)
        selectable = torch.where(valid, scores, torch.full_like(scores, ATTENTION_MASK_FILL))
        n_cand = scores.shape[-1]
        k_eff = min(k, n_cand)
        if k_eff >= n_cand:
            selected = torch.arange(n_cand, device=scores.device, dtype=torch.long).expand(
                scores.shape[0], n_cand
            )
            hard_mask = torch.ones_like(scores)
        else:
            selected = selectable.topk(k_eff, dim=-1).indices
            hard_mask = torch.zeros_like(scores).scatter_(1, selected, 1.0)
        valid_f = valid.to(dtype=scores.dtype)
        soft_masked = scores * valid_f
        hard_masked = hard_mask * valid_f
        mask_ste = ((hard_masked - soft_masked).detach() + soft_masked) * valid_f
        return mask_ste, selected, soft_masked, raw_scores

    def forward(
        self,
        features: torch.Tensor,
        hilbert_order: torch.Tensor,
        depths: torch.Tensor,
        k: int,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid = self._combine_valid_mask(depths, features[..., 0], valid_mask)
        combined = self.feature_proj(features) + self.complexity(
            features, hilbert_order, valid_mask=valid
        )
        dense = entmax_1_5(combined, dim=1, valid_mask=valid)
        scores = dense.mean(dim=-1)
        if self.enable_grad_firewall:
            scores = _EntmaxGradFirewall.apply(scores, self.nonfinite_grad_count)
        selectable = torch.where(valid, scores, torch.full_like(scores, ATTENTION_MASK_FILL))
        chosen = selectable.topk(min(k, scores.shape[-1]), dim=-1).indices
        mask = selectable.new_zeros(selectable.shape, dtype=torch.bool).scatter_(1, chosen, True)
        mask = mask & valid
        return mask, scores


__all__ = [
    "HilbertLocalComplexity",
    "HilbertOrderedEntmaxSplitter",
    "entmax_1_5",
]
