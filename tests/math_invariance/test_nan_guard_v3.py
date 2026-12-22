"""NaNGuard 的 skip 判定。

文档 §5.1.3 的核心契约::

    True  = 数值健康，执行 optimizer step
    False = 拦截，跳过 optimizer step

    loss 为 None 或非有限 → issue_count += 1，
        返回 not (skip_on_nan and issue_count > 0)
    某个参数梯度 NaN/Inf → 同样 issue_count += 1，同一 skip 判定
    干净的 step（有限 loss + 有限梯度）→ True

    check_frequency = N：step_count 不能被 N 整除时直接 True，不检查

这是训练器循环里的标量判定，位于 training/callbacks，不在模型热路径，
所以返回 Python bool、按需 host 同步是合法的。
"""

from __future__ import annotations

import torch
from torch import nn

from fractal_curve_vit.utils.nan_guard import NaNGuard


def _model_with_grad(value: float) -> nn.Module:
    module = nn.Linear(1, 1, bias=False)
    module.weight.grad = torch.tensor([[value]])
    return module


def test_finite_loss_and_grads_proceed() -> None:
    guard = NaNGuard()
    assert guard.is_healthy(torch.tensor(1.0), _model_with_grad(0.5)) is True
    assert guard.issue_count == 0
    assert guard.step_count == 1


def test_nonfinite_loss_skips_when_skip_on_nan() -> None:
    guard = NaNGuard(skip_on_nan=True)
    assert guard.is_healthy(torch.tensor(float("nan"))) is False
    assert guard.issue_count == 1
    assert guard.nan_count == 1
    assert guard.inf_count == 0


def test_inf_loss_counts_as_inf() -> None:
    guard = NaNGuard(skip_on_nan=True)
    assert guard.is_healthy(torch.tensor(float("inf"))) is False
    assert guard.inf_count == 1
    assert guard.nan_count == 0


def test_none_loss_is_unhealthy() -> None:
    guard = NaNGuard(skip_on_nan=True)
    assert guard.is_healthy(None) is False
    assert guard.issue_count == 1


def test_skip_disabled_proceeds_but_still_counts() -> None:
    guard = NaNGuard(skip_on_nan=False)
    assert guard.is_healthy(torch.tensor(float("nan"))) is True
    assert guard.issue_count == 1


def test_nan_gradient_skips() -> None:
    guard = NaNGuard(skip_on_nan=True)
    assert guard.is_healthy(torch.tensor(1.0), _model_with_grad(float("nan"))) is False
    assert guard.nan_count == 1
    assert guard.issue_count == 1


def test_inf_gradient_skips() -> None:
    guard = NaNGuard(skip_on_nan=True)
    assert guard.is_healthy(torch.tensor(1.0), _model_with_grad(float("inf"))) is False
    assert guard.inf_count == 1


def test_clean_step_after_issue_proceeds_again() -> None:
    guard = NaNGuard(skip_on_nan=True)
    assert guard.is_healthy(torch.tensor(float("nan"))) is False
    # 下一步 loss 与梯度都有限 → 回到 True，issue_count 不清零
    assert guard.is_healthy(torch.tensor(1.0), _model_with_grad(0.0)) is True
    assert guard.issue_count == 1


def test_check_frequency_skips_intermediate_steps() -> None:
    guard = NaNGuard(skip_on_nan=True, check_frequency=3)
    # step 1、2 不检查，即使 loss 非有限也返回 True
    assert guard.is_healthy(torch.tensor(float("nan"))) is True
    assert guard.is_healthy(torch.tensor(float("nan"))) is True
    assert guard.issue_count == 0
    # step 3 检查
    assert guard.is_healthy(torch.tensor(float("nan"))) is False
    assert guard.issue_count == 1
    assert guard.step_count == 3


def test_none_grad_is_ignored() -> None:
    guard = NaNGuard(skip_on_nan=True)
    module = nn.Linear(1, 1, bias=False)  # 未 backward，grad 为 None
    assert guard.is_healthy(torch.tensor(1.0), module) is True
    assert guard.issue_count == 0
