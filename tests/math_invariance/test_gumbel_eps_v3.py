"""Gumbel 噪声的 EPS 下钳（不变量 #4）。

文档 §5.4 / A3::

    g = -log(-log(uniform.clamp(min=EPS)))   # GUMBEL_EPSILON = 1e-6

uniform = 0 时若不钳制，log(0) = -inf 会污染 soft 代理，反向梯度变 NaN。
钳到 EPS 后 g 有限，等于闭式 -log(-log(EPS))。这是 FP32 安全边界。
"""

from __future__ import annotations

import math

import torch

from fractal_curve_vit.core.constants import EPS, GUMBEL_EPSILON
from fractal_curve_vit.models.hilbert_splitter import gumbel_ste


def test_gumbel_epsilon_equals_eps() -> None:
    assert GUMBEL_EPSILON == EPS == 1e-6


def test_zero_uniform_keeps_backward_finite() -> None:
    logits = torch.tensor([[0.2, -0.1, 0.4, 0.0]], requires_grad=True)
    uniform = torch.tensor([[0.0, 0.5, 0.9, 0.25]])
    mask = gumbel_ste(logits, k=2, tau=1.0, gamma=1.0, uniform=uniform, hard=False)
    assert torch.isfinite(mask).all()
    mask.sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_clamped_gumbel_matches_closed_form_at_eps() -> None:
    g_zero = -math.log(-math.log(EPS))
    assert math.isfinite(g_zero)
    uniform = torch.tensor([[0.0, 0.5]])
    expected = -torch.log(-torch.log(uniform.clamp(min=EPS)))
    torch.testing.assert_close(expected[0, 0], torch.tensor(g_zero), atol=1e-6, rtol=1e-6)
    assert torch.isfinite(expected).all()
