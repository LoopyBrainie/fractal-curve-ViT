"""H1SS 公理 A3：Gumbel-STE。

    g = -log(-log(uniform.clamp(min=EPS)))
    noisy = logits * gamma + g
    hard = topk(noisy, K)
    soft = softmax(noisy / max(tau, 0.3))
    ste = (hard - soft).detach() + soft

前向值等于 hard。反向梯度等于 soft。hard=True 时不加噪声。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fractal_curve_vit.core.constants import EPS, TEMPERATURE_MIN
from fractal_curve_vit.models.hilbert_splitter import gumbel_ste


def _gumbel(uniform: torch.Tensor) -> torch.Tensor:
    return -torch.log(-torch.log(uniform.clamp(min=EPS)))


def test_forward_is_hard_topk_and_backward_is_soft() -> None:
    logits = torch.tensor([[0.2, 1.5, -0.4, 0.7, 2.0]], requires_grad=True)
    uniform = torch.tensor([[0.1, 0.3, 0.5, 0.7, 0.9]])
    mask = gumbel_ste(logits, k=2, tau=1.0, gamma=2.0, uniform=uniform)
    noisy = logits.detach() * 2.0 + _gumbel(uniform)
    hard = torch.zeros_like(noisy)
    hard.scatter_(-1, noisy.topk(2, dim=-1).indices, 1.0)
    torch.testing.assert_close(mask, hard, atol=1e-5, rtol=1e-5)
    mask.sum().backward()
    soft_logits = logits.detach().clone().requires_grad_(True)
    soft = F.softmax((soft_logits * 2.0 + _gumbel(uniform)) / 1.0, dim=-1)
    soft.sum().backward()
    torch.testing.assert_close(logits.grad, soft_logits.grad, atol=1e-5, rtol=1e-5)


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


def test_hard_mode_is_deterministic() -> None:
    logits = torch.tensor([[0.4, -0.2, 1.1, 0.3]])
    first = gumbel_ste(logits, k=2, tau=0.5, gamma=1.0, hard=True)
    second = gumbel_ste(logits, k=2, tau=0.5, gamma=1.0, hard=True)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    expected = torch.zeros_like(logits)
    expected.scatter_(-1, logits.topk(2, dim=-1).indices, 1.0)
    torch.testing.assert_close(first, expected, atol=1e-6, rtol=1e-6)


def test_no_host_sync() -> None:
    source = open(
        "/home/brra1n0/myProject/fractal-curve-ViT/src/fractal_curve_vit/models/hilbert_splitter.py"
    ).read()
    assert ".item()" not in source
    assert "torch._dynamo.disable" not in source
    assert "for k in range" not in source
