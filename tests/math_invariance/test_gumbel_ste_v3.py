"""H1SS 公理 A3：零均值中心化中点阈值 Sigmoid STE。

    z0 = logits - mean(logits)
    noisy = z0 * gamma + g          # hard=True 时不加 g
    t = 0.5 * (z_(K) + z_(K+1)).detach()
    soft = sigmoid((noisy - t) / max(tau, 0.3))
    ste = (hard_mask - soft).detach() + soft
"""

from __future__ import annotations

from pathlib import Path

import torch

from fractal_curve_vit.core.constants import EPS, TEMPERATURE_MIN
from fractal_curve_vit.models.hilbert_splitter import gumbel_ste

_SPLITTER_SRC = Path(__file__).resolve().parents[2] / "src/fractal_curve_vit/models/hilbert_splitter.py"


def _gumbel(uniform: torch.Tensor) -> torch.Tensor:
    return -torch.log(-torch.log(uniform.clamp(min=EPS, max=1.0 - EPS)))


def test_forward_is_hard_topk_and_backward_is_midpoint_sigmoid() -> None:
    logits = torch.tensor([[0.2, 1.5, -0.4, 0.7, 2.0]], requires_grad=True)
    uniform = torch.tensor([[0.1, 0.3, 0.5, 0.7, 0.9]])
    mask = gumbel_ste(logits, k=2, tau=1.0, gamma=2.0, uniform=uniform)

    centered = logits.detach() - logits.detach().mean(dim=-1, keepdim=True)
    noisy = centered * 2.0 + _gumbel(uniform)
    top_vals, top_idx = noisy.topk(3, dim=-1)
    hard = torch.zeros_like(noisy).scatter_(-1, top_idx[..., :2], 1.0)
    torch.testing.assert_close(mask, hard, atol=1e-5, rtol=1e-5)

    mask.sum().backward()
    thresh = 0.5 * (top_vals[..., 1:2] + top_vals[..., 2:3]).detach()
    soft_logits = logits.detach().clone().requires_grad_(True)
    soft_centered = soft_logits - soft_logits.mean(dim=-1, keepdim=True)
    soft = torch.sigmoid((soft_centered * 2.0 + _gumbel(uniform) - thresh) / 1.0)
    soft.sum().backward()
    torch.testing.assert_close(logits.grad, soft_logits.grad, atol=1e-5, rtol=1e-5)


def test_shift_invariance_zero_bias_gradient_drift() -> None:
    logits = torch.tensor([[0.2, 1.5, -0.4, 0.7, 2.0]], requires_grad=True)
    mask = gumbel_ste(logits, k=2, tau=0.5, gamma=1.0, hard=True)
    mask.sum().backward()
    assert logits.grad is not None
    torch.testing.assert_close(logits.grad.sum(), torch.tensor(0.0), atol=1e-6, rtol=0)


def test_temperature_floor_is_applied() -> None:
    assert TEMPERATURE_MIN == 0.3
    logits = torch.tensor([[1.0, 0.0, -1.0]], requires_grad=True)
    uniform = torch.full((1, 3), 0.5)
    low = gumbel_ste(logits, k=1, tau=0.05, gamma=1.0, uniform=uniform)
    low.sum().backward()
    other = logits.detach().clone().requires_grad_(True)
    floored = gumbel_ste(other, k=1, tau=0.3, gamma=1.0, uniform=uniform)
    floored.sum().backward()
    torch.testing.assert_close(logits.grad, other.grad, atol=1e-5, rtol=1e-5)


def test_hard_mode_is_deterministic_and_k_ge_n_safe() -> None:
    logits = torch.tensor([[0.4, -0.2, 1.1, 0.3]])
    first = gumbel_ste(logits, k=2, tau=0.5, gamma=1.0, hard=True)
    second = gumbel_ste(logits, k=2, tau=0.5, gamma=1.0, hard=True)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    expected = torch.zeros_like(logits).scatter_(-1, logits.topk(2, dim=-1).indices, 1.0)
    torch.testing.assert_close(first, expected, atol=1e-6, rtol=1e-6)

    full = gumbel_ste(logits, k=10, tau=1.0, hard=True)
    torch.testing.assert_close(full, torch.ones_like(logits))


def test_no_host_sync() -> None:
    source = _SPLITTER_SRC.read_text(encoding="utf-8")
    assert ".item()" not in source
    assert "torch._dynamo.disable" not in source
    assert "for k in range" not in source
