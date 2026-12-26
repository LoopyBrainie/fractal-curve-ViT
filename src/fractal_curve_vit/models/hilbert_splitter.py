"""H1SS 的 Gumbel-STE。

    masked_mean = sum(logits * valid_mask) / sum(valid_mask)
    g = -log(-log(uniform.clamp(min=EPS)))
    noisy = (logits - masked_mean) * gamma + g      # hard=True 时不加 g
    noisy = where(valid_mask, noisy, ATTENTION_MASK_FILL)
    hard = top-k(noisy)
    soft = sigmoid((noisy - thresh) / max(tau, TEMPERATURE_MIN)) * valid_mask
    ste = ((hard - soft).detach() + soft) * valid_mask
"""

from __future__ import annotations

import torch
from torch import nn

from fractal_curve_vit.core.constants import (
    ATTENTION_MASK_FILL,
    EPS,
    K_MAX_HARD_LIMIT,
    K_MIN_HARD_LIMIT,
    SPLITTER_TEMP_START,
    TEMPERATURE_MIN,
    clamp_temperature,
)
from fractal_curve_vit.models.fractal_path import compact_valid_order


def _expand_valid_mask(
    valid_mask: torch.Tensor | None,
    logits: torch.Tensor,
) -> torch.Tensor | None:
    if valid_mask is None:
        return None
    mask = valid_mask.to(device=logits.device, dtype=torch.bool)
    if mask.ndim < logits.ndim:
        mask = mask.view(*((1,) * (logits.ndim - mask.ndim)), *mask.shape)
    return mask.expand_as(logits)


def _gumbel_ste_with_probs(
    logits: torch.Tensor,
    k: int,
    tau: float,
    gamma: float | torch.Tensor = 1.0,
    uniform: torch.Tensor | None = None,
    hard: bool = False,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """零均值中心化（支持 masked mean）+ 中点阈值 Sigmoid STE。"""
    mask = _expand_valid_mask(valid_mask, logits)
    if mask is None:
        centered = logits - logits.mean(dim=-1, keepdim=True)
    else:
        mask_f = mask.to(dtype=logits.dtype)
        denom = mask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        masked_mean = (logits * mask_f).sum(dim=-1, keepdim=True) / denom
        centered = (logits - masked_mean) * mask_f

    scaled = centered * gamma
    if hard:
        noisy = scaled
    else:
        noise_source = torch.rand_like(logits) if uniform is None else uniform
        gumbel = -torch.log(-torch.log(noise_source.clamp(min=EPS, max=1.0 - EPS)))
        noisy = scaled + gumbel

    if mask is not None:
        noisy = torch.where(mask, noisy, torch.full_like(noisy, ATTENTION_MASK_FILL))

    n_cand = noisy.shape[-1]
    k_eff = min(k, n_cand)
    if mask is None:
        if k_eff >= n_cand:
            selected = (
                torch.arange(n_cand, device=logits.device, dtype=torch.long)
                .expand(*noisy.shape[:-1], n_cand)
            )
            ones = torch.ones_like(noisy)
            return ones, selected, ones
        top_vals, top_idx = noisy.topk(k_eff + 1, dim=-1)
        selected = top_idx[..., :k_eff]
        thresh = 0.5 * (top_vals[..., k_eff - 1 : k_eff] + top_vals[..., k_eff : k_eff + 1]).detach()
        temperature = torch.as_tensor(tau, device=logits.device, dtype=torch.float32).clamp(
            min=TEMPERATURE_MIN
        )
        soft = torch.sigmoid(
            (noisy.to(dtype=torch.float32) - thresh.to(dtype=torch.float32)) / temperature
        ).to(dtype=logits.dtype)
        hard_mask = torch.zeros_like(logits).scatter_(-1, selected, 1.0)
        mask_ste = (hard_mask - soft).detach() + soft
        return mask_ste, selected, soft

    valid_f = mask.to(dtype=logits.dtype)
    n_valid = valid_f.sum(dim=-1, keepdim=True)
    masked_mean_noisy = (noisy * valid_f).sum(dim=-1, keepdim=True) / n_valid.clamp(min=1.0)
    if k_eff < n_cand:
        top_vals, top_idx = noisy.topk(k_eff + 1, dim=-1)
        selected = top_idx[..., :k_eff]
        thresh_mid = 0.5 * (
            top_vals[..., k_eff - 1 : k_eff] + top_vals[..., k_eff : k_eff + 1]
        ).detach()
        thresh = torch.where(k_eff < n_valid, thresh_mid, masked_mean_noisy.detach())
        hard_mask = torch.zeros_like(logits).scatter_(-1, selected, 1.0)
    else:
        selected = torch.arange(n_cand, device=logits.device, dtype=torch.long).expand(
            *noisy.shape[:-1], n_cand
        )
        thresh = masked_mean_noisy.detach()
        hard_mask = torch.ones_like(logits)

    temperature = torch.as_tensor(tau, device=logits.device, dtype=torch.float32).clamp(
        min=TEMPERATURE_MIN
    )
    soft = torch.sigmoid(
        (noisy.to(dtype=torch.float32) - thresh.to(dtype=torch.float32)) / temperature
    ).to(dtype=logits.dtype)
    soft = soft * valid_f
    hard_mask = hard_mask * valid_f
    mask_ste = ((hard_mask - soft).detach() + soft) * valid_f
    return mask_ste, selected, soft


def gumbel_ste(
    logits: torch.Tensor,
    k: int,
    tau: float,
    gamma: float | torch.Tensor = 1.0,
    uniform: torch.Tensor | None = None,
    hard: bool = False,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """返回直通估计的选择掩码，形状与 ``logits`` 相同。"""
    mask_ste, _, _ = _gumbel_ste_with_probs(
        logits,
        k=k,
        tau=tau,
        gamma=gamma,
        uniform=uniform,
        hard=hard,
        valid_mask=valid_mask,
    )
    return mask_ste


def _gumbel_ste_with_indices(
    logits: torch.Tensor,
    k: int,
    tau: float,
    gamma: float | torch.Tensor = 1.0,
    uniform: torch.Tensor | None = None,
    hard: bool = False,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 ``(mask_ste, selected_indices)``，纯张量无 host 同步。"""
    mask_ste, selected, _ = _gumbel_ste_with_probs(
        logits,
        k=k,
        tau=tau,
        gamma=gamma,
        uniform=uniform,
        hard=hard,
        valid_mask=valid_mask,
    )
    return mask_ste, selected


class HilbertScoreSmoother(nn.Module):
    """在 Hilbert 序上做长度不变的 1D 平滑。初始核是恒等。"""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=5, padding=2, bias=False)
        nn.init.zeros_(self.conv.weight)
        with torch.no_grad():
            self.conv.weight[0, 0, 2] = 1.0

    def forward(
        self,
        scores: torch.Tensor,
        hilbert_order: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batched = scores.unsqueeze(0) if scores.ndim == 1 else scores
        order = None if hilbert_order is None else (
            hilbert_order if hilbert_order.ndim == batched.ndim else hilbert_order.unsqueeze(0)
        )
        if valid_mask is None:
            ordered = batched if order is None else batched.gather(-1, order)
            smoothed = self.conv(ordered.unsqueeze(1)).squeeze(1)
            if order is None:
                restored = smoothed
            else:
                restored = torch.empty_like(smoothed).scatter_(-1, order, smoothed)
            return restored.squeeze(0) if scores.ndim == 1 else restored

        mask = _expand_valid_mask(valid_mask, batched)
        assert mask is not None
        base_order = (
            torch.arange(batched.shape[-1], device=batched.device, dtype=torch.long).expand_as(batched)
            if order is None
            else order
        )
        valid_ordered = mask.gather(-1, base_order)
        pos = torch.arange(batched.shape[-1], device=batched.device, dtype=torch.long).expand_as(
            base_order
        )
        compact_pos = compact_valid_order(pos, valid_ordered)
        compact_order = base_order.gather(-1, compact_pos)
        valid_compact_f = mask.gather(-1, compact_order).to(dtype=batched.dtype)
        ordered = batched.gather(-1, compact_order) * valid_compact_f
        smoothed = self.conv(ordered.unsqueeze(1)).squeeze(1) * valid_compact_f
        restored = torch.zeros_like(smoothed).scatter_(-1, compact_order, smoothed)
        return restored.squeeze(0) if scores.ndim == 1 else restored


class HilbertOptimalSplitter(nn.Module):
    """Hilbert 平滑之后做零均值中心化中点 Sigmoid STE。``k`` 为必填且受 T3 硬边界约束。"""

    def __init__(
        self,
        k: int,
        temperature: float = SPLITTER_TEMP_START,
    ) -> None:
        super().__init__()
        resolved_k = int(k)
        if not (K_MIN_HARD_LIMIT <= resolved_k <= K_MAX_HARD_LIMIT):
            raise ValueError(
                f"k must be in [{K_MIN_HARD_LIMIT}, {K_MAX_HARD_LIMIT}], got {resolved_k}"
            )
        self.k = resolved_k
        self.register_buffer(
            "temperature",
            torch.tensor(clamp_temperature(float(temperature)), dtype=torch.float32),
            persistent=True,
        )
        self.smoother = HilbertScoreSmoother()
        self.logit_scale = nn.Parameter(torch.zeros(()))

    def select_topk_ste_with_probs(
        self,
        scores: torch.Tensor,
        hard: bool | None = None,
        uniform: torch.Tensor | None = None,
        hilbert_order: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 ``(mask_ste, selected, soft_probs)``，``hard=None`` 时自动跟随训练态。"""
        smoothed = self.smoother(scores, hilbert_order, valid_mask=valid_mask)
        use_hard = (not self.training) if hard is None else (hard or (not self.training))
        return _gumbel_ste_with_probs(
            smoothed,
            k=self.k,
            tau=self.temperature,
            gamma=self.logit_scale.exp(),
            uniform=uniform,
            hard=use_hard,
            valid_mask=valid_mask,
        )

    def select_topk_ste(
        self,
        scores: torch.Tensor,
        hard: bool | None = None,
        uniform: torch.Tensor | None = None,
        hilbert_order: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Hilbert 平滑 + 中点 Sigmoid STE，同时返回 ``(mask_ste, topk_indices)``。"""
        mask_ste, selected, _ = self.select_topk_ste_with_probs(
            scores,
            hard=hard,
            uniform=uniform,
            hilbert_order=hilbert_order,
            valid_mask=valid_mask,
        )
        return mask_ste, selected

    def forward(
        self,
        scores: torch.Tensor,
        hard: bool | None = None,
        uniform: torch.Tensor | None = None,
        hilbert_order: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask, _ = self.select_topk_ste(
            scores,
            hard=hard,
            uniform=uniform,
            hilbert_order=hilbert_order,
            valid_mask=valid_mask,
        )
        return mask

    def set_temperature(self, temperature: float | torch.Tensor) -> torch.Tensor:
        """就地更新持久化 0-D 温度 buffer：``T = max(t, TEMPERATURE_MIN)``。"""
        if isinstance(temperature, torch.Tensor):
            clamped = temperature.to(
                device=self.temperature.device, dtype=torch.float32
            ).clamp(min=TEMPERATURE_MIN)
            with torch.no_grad():
                self.temperature.copy_(clamped)
            return self.temperature
        clamped_value = clamp_temperature(float(temperature))
        with torch.no_grad():
            self.temperature.fill_(clamped_value)
        return self.temperature


def selected_indices(
    splitter: HilbertOptimalSplitter,
    scores: torch.Tensor,
    hard: bool = True,
    uniform: torch.Tensor | None = None,
    hilbert_order: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """硬选择下，返回分数最高的 K 个位置。"""
    mask = splitter(
        scores, hard=hard, uniform=uniform, hilbert_order=hilbert_order, valid_mask=valid_mask
    )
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
