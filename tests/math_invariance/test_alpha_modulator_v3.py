"""R7-A AlphaModulator（深度相关 logit 缩放）。

公式取 R7 设计文档（2026-06-11，用户裁定）::

    alpha_bounded = 2·tanh(alpha_raw/2) ∈ (−2, 2)，alpha_raw 初始 0
    rho = 1 + alpha_bounded·(H/H_max − 0.5)
    rho = clamp(rho, min=EPS, max=2.0)
    M = rho · logit_scale

alpha_raw=0 → alpha_bounded=0 → rho=1 → M=logit_scale（恒等）。
H 是 batch 平均有效深度，H_max=max_level。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.constants import EPS
from fractal_curve_vit.models.alpha_modulator import AlphaModulator


def test_identity_at_zero_init() -> None:
    mod = AlphaModulator(logit_scale=1.0)
    torch.testing.assert_close(mod.alpha_raw.detach(), torch.zeros(1))
    H = torch.tensor([0.0, 1.0, 2.0])
    M = mod(H, H_max=2.0)
    torch.testing.assert_close(M, torch.ones(3), atol=1e-6, rtol=0)


def test_alpha_bounded_within_open_interval() -> None:
    mod = AlphaModulator()
    for value in (-100.0, -1.0, 0.0, 1.0, 100.0):
        with torch.no_grad():
            mod.alpha_raw.fill_(value)
        b = mod.alpha_bounded()
        assert (b.abs() <= 2.0).all()  # float tanh 大输入饱和到 ±2


def test_m_equals_rho_times_logit_scale() -> None:
    mod = AlphaModulator(logit_scale=3.0)
    with torch.no_grad():
        mod.alpha_raw.fill_(1.0)
    H = torch.tensor([0.0, 1.0, 2.0])
    H_max = 2.0
    rho = (1.0 + mod.alpha_bounded() * (H / H_max - 0.5)).clamp(min=EPS, max=2.0)
    torch.testing.assert_close(mod(H, H_max), rho * 3.0, atol=1e-6, rtol=1e-6)


def test_positive_alpha_reduces_shallow_amplifies_deep() -> None:
    # 公式 rho=1+α_b·(H/H_max−0.5)：α>0 时浅层(H=0) rho<1、深层(H=H_max) rho>1。
    # 源 docstring 的“浅层放大” verbal 描述与公式相反，按公式为准。
    mod = AlphaModulator(logit_scale=1.0)
    with torch.no_grad():
        mod.alpha_raw.fill_(1.0)  # alpha_bounded > 0
    H = torch.tensor([0.0, 2.0])  # 浅 vs 深
    M = mod(H, H_max=2.0)
    assert M[0] < 1.0  # 浅层缩小
    assert M[1] > 1.0  # 深层放大


def test_rho_clamped_to_two() -> None:
    mod = AlphaModulator(logit_scale=1.0)
    with torch.no_grad():
        mod.alpha_raw.fill_(100.0)  # alpha_bounded → 2
    H = torch.tensor([0.0])  # ratio 0 → rho = 1 + 2*(−0.5)·... 取浅层极端
    M = mod(H, H_max=2.0)
    assert (M <= 2.0 + 1e-6).all()
    assert (M >= EPS - 1e-9).all()
