"""H1SS 的 Gumbel-STE。

    g = -log(-log(uniform.clamp(min=EPS)))
    noisy = logits * gamma + g          # hard=True 时不加 g
    hard = top-k(noisy)
    soft = softmax(noisy / max(tau, TEMPERATURE_MIN))
    ste = (hard - soft).detach() + soft

前向等于 hard，反向等于 soft。K 由调用方传入，不在这里写死。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.constants import (
    EPS,
    HMFT_K_HARD_GLOBAL_POOL,
    SPLITTER_TEMP_START,
    TEMPERATURE_MIN,
    clamp_temperature,
)
from torch import nn


def _gumbel_ste_with_probs(
    logits: torch.Tensor,
    k: int,
    tau: float,
    gamma: float | torch.Tensor = 1.0,
    uniform: torch.Tensor | None = None,
    hard: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """零均值中心化 + 中点阈值 Sigmoid STE，返回 ``(mask_ste, selected, soft_probs)``。

    - 零均值中心化 ``z0 = logits - mean(logits)`` 消除常数平移导致的无界偏置漂移；
    - 中点阈值 ``t = 0.5 * (z_(K) + z_(K+1)).detach()`` 避免边界 token 承受 O(K) 梯度尖峰；
    - ``k >= N_cand`` 时全选并跳过 ``topk(k + 1)`` 越界调用。
    """
    centered = logits - logits.mean(dim=-1, keepdim=True)
    scaled = centered * gamma
    if hard:
        noisy = scaled
    else:
        noise_source = torch.rand_like(logits) if uniform is None else uniform
        gumbel = -torch.log(-torch.log(noise_source.clamp(min=EPS, max=1.0 - EPS)))
        noisy = scaled + gumbel

    n_cand = noisy.shape[-1]
    k_eff = min(k, n_cand)
    if k_eff >= n_cand:
        selected = (
            torch.arange(n_cand, device=logits.device, dtype=torch.long)
            .expand(*noisy.shape[:-1], n_cand)
        )
        soft = torch.ones_like(noisy)
        mask_ste = torch.ones_like(noisy)
        return mask_ste, selected, soft

    top_vals, top_idx = noisy.topk(k_eff + 1, dim=-1)
    selected = top_idx[..., :k_eff]
    thresh = 0.5 * (top_vals[..., k_eff - 1 : k_eff] + top_vals[..., k_eff : k_eff + 1]).detach()
    temperature = torch.as_tensor(tau, device=logits.device, dtype=logits.dtype).clamp(
        min=TEMPERATURE_MIN
    )
    soft = torch.sigmoid((noisy - thresh) / temperature)
    hard_mask = torch.zeros_like(logits).scatter_(-1, selected, 1.0)
    mask_ste = (hard_mask - soft).detach() + soft
    return mask_ste, selected, soft


def gumbel_ste(
    logits: torch.Tensor,
    k: int,
    tau: float,
    gamma: float | torch.Tensor = 1.0,
    uniform: torch.Tensor | None = None,
    hard: bool = False,
) -> torch.Tensor:
    """返回直通估计的选择掩码，形状与 ``logits`` 相同。"""
    mask_ste, _, _ = _gumbel_ste_with_probs(
        logits, k=k, tau=tau, gamma=gamma, uniform=uniform, hard=hard
    )
    return mask_ste


def _gumbel_ste_with_indices(
    logits: torch.Tensor,
    k: int,
    tau: float,
    gamma: float | torch.Tensor = 1.0,
    uniform: torch.Tensor | None = None,
    hard: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 ``(mask_ste, selected_indices)``，纯张量无 host 同步。"""
    mask_ste, selected, _ = _gumbel_ste_with_probs(
        logits, k=k, tau=tau, gamma=gamma, uniform=uniform, hard=hard
    )
    return mask_ste, selected




class HilbertScoreSmoother(nn.Module):
    """在 Hilbert 序上做长度不变的 1D 平滑。初始核是恒等。"""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=5, padding=2, bias=True)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)
        with torch.no_grad():
            self.conv.weight[0, 0, 2] = 1.0

    def forward(
        self,
        scores: torch.Tensor,
        hilbert_order: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batched = scores.unsqueeze(0) if scores.ndim == 1 else scores
        order = None if hilbert_order is None else (
            hilbert_order if hilbert_order.ndim == batched.ndim else hilbert_order.unsqueeze(0)
        )
        ordered = batched if order is None else batched.gather(-1, order)
        smoothed = self.conv(ordered.unsqueeze(1)).squeeze(1)
        if order is None:
            restored = smoothed
        else:
            restored = torch.empty_like(smoothed).scatter_(-1, order, smoothed)
        return restored.squeeze(0) if scores.ndim == 1 else restored


class HilbertOptimalSplitter(nn.Module):
    """Hilbert 平滑之后做零均值中心化中点 Sigmoid STE。K 默认取全局常量。"""

    def __init__(
        self,
        k: int | None = None,
        temperature: float = SPLITTER_TEMP_START,
    ) -> None:
        super().__init__()
        resolved_k = HMFT_K_HARD_GLOBAL_POOL if k is None else int(k)
        if resolved_k < 1:
            raise ValueError(f"k must be positive, got {resolved_k}")
        self.k = resolved_k
        self.temperature = clamp_temperature(float(temperature))
        self.smoother = HilbertScoreSmoother()
        self.logit_scale = nn.Parameter(torch.zeros(()))

    def select_topk_ste_with_probs(
        self,
        scores: torch.Tensor,
        hard: bool | None = None,
        uniform: torch.Tensor | None = None,
        hilbert_order: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 ``(mask_ste, selected, soft_probs)``，``hard=None`` 时自动跟随训练态。"""
        smoothed = self.smoother(scores, hilbert_order)
        use_hard = (not self.training) if hard is None else (hard or (not self.training))
        return _gumbel_ste_with_probs(
            smoothed,
            k=self.k,
            tau=self.temperature,
            gamma=self.logit_scale.exp(),
            uniform=uniform,
            hard=use_hard,
        )

    def select_topk_ste(
        self,
        scores: torch.Tensor,
        hard: bool | None = None,
        uniform: torch.Tensor | None = None,
        hilbert_order: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Hilbert 平滑 + 中点 Sigmoid STE，同时返回 ``(mask_ste, topk_indices)``。"""
        mask_ste, selected, _ = self.select_topk_ste_with_probs(
            scores,
            hard=hard,
            uniform=uniform,
            hilbert_order=hilbert_order,
        )
        return mask_ste, selected

    def forward(
        self,
        scores: torch.Tensor,
        hard: bool | None = None,
        uniform: torch.Tensor | None = None,
        hilbert_order: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask, _ = self.select_topk_ste(
            scores,
            hard=hard,
            uniform=uniform,
            hilbert_order=hilbert_order,
        )
        return mask

    def set_temperature(self, temperature: float | torch.Tensor) -> float | torch.Tensor:
        """``T = max(t, TEMPERATURE_MIN)``。"""
        if isinstance(temperature, torch.Tensor):
            clamped = temperature.to(dtype=torch.float32).clamp(min=TEMPERATURE_MIN)
            self.temperature = clamped
            return clamped
        clamped_value = clamp_temperature(float(temperature))
        self.temperature = clamped_value
        return clamped_value


def selected_indices(
    splitter: HilbertOptimalSplitter,
    scores: torch.Tensor,
    hard: bool = True,
    uniform: torch.Tensor | None = None,
    hilbert_order: torch.Tensor | None = None,
) -> torch.Tensor:
    """硬选择下，返回分数最高的 K 个位置。K 来自 splitter，不在这里写死。"""
    mask = splitter(scores, hard=hard, uniform=uniform, hilbert_order=hilbert_order)
    return torch.nonzero(mask == 1, as_tuple=False).flatten()


def split_results_from_mask(
    boxes: torch.Tensor,
    depths: torch.Tensor,
    mask: torch.Tensor,
) -> list[object]:
    """把硬掩码变成 PatchEmbed 需要的候选列表。这是宿主边界，不在算子热路径上。"""
    if boxes.ndim == 2:
        boxes = boxes.unsqueeze(0)
        depths = depths.unsqueeze(0)
        mask = mask.unsqueeze(0)
    results = []
    for batch in range(boxes.shape[0]):
        chosen = torch.nonzero(mask[batch] == 1, as_tuple=False).flatten().tolist()
        tokens = []
        for index in chosen:
            box = boxes[batch, index].tolist()
            tokens.append(
                _SelectedToken(depth=int(depths[batch, index]), box=tuple(box))
            )
        results.append(_SplitResult(num_tokens=len(tokens), tokens=tokens))
    return results


class _SelectedToken:
    def __init__(self, depth: int, box: tuple[float, float, float, float]) -> None:
        self.depth = depth
        self.region = _Box(*box)


class _Box:
    def __init__(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2


class _SplitResult:
    def __init__(self, num_tokens: int, tokens: list[_SelectedToken]) -> None:
        self.num_tokens = num_tokens
        self.tokens = tokens


__all__ = [
    "HilbertOptimalSplitter",
    "HilbertScoreSmoother",
    "gumbel_ste",
    "selected_indices",
    "split_results_from_mask",
]
