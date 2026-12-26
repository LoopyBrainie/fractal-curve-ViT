"""梯度监控诊断。

非有限梯度无分支地映成 nan=0、+inf=1、-inf=-1。
``norm < 1e-8`` 记为死节点。统计保持为张量，hook 内不读标量。
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from fractal_curve_vit.utils.gradient_monitor import GradientFlowMonitor, sanitize_grad


def test_nonfinite_map_is_unconditional() -> None:
    grad = torch.tensor([1.5, float("nan"), float("inf"), float("-inf")])
    torch.testing.assert_close(
        sanitize_grad(grad),
        torch.tensor([1.5, 0.0, 1.0, -1.0]),
    )
    source = Path(
        "/home/brra1n0/myProject/fractal-curve-ViT/src/fractal_curve_vit/utils/gradient_monitor.py"
    ).read_text()
    assert "isfinite" not in source
    assert "isnan" not in source
    assert "isinf" not in source
    assert "nan_to_num" in source
    assert ".item()" not in source


def test_dead_node_threshold() -> None:
    module = nn.Linear(2, 1, bias=False)
    monitor = GradientFlowMonitor(module, enabled=False)
    module.weight.grad = torch.tensor([[1e-9, 0.0]])
    monitor.record()
    module.weight.grad = torch.tensor([[1e-7, 0.0]])
    monitor.record()
    assert torch.equal(monitor.grad_zero_count, torch.tensor(1))
    assert torch.equal(monitor.total_samples, torch.tensor(2))
    torch.testing.assert_close(monitor.grad_norm_history[0], torch.tensor(1e-9))
    table = monitor.generate_table()
    torch.testing.assert_close(table["zero_grad_ratio"], torch.tensor(0.5))


def test_hook_sanitizes_and_does_not_stack() -> None:
    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.ones(4))

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return (self.p * value).sum()

    module = Tiny()
    monitor = GradientFlowMonitor(module, enabled=True, attach_sanitize_hooks=True)
    first = len(monitor._hooks)
    monitor.attach()
    assert len(monitor._hooks) == first
    value = torch.tensor([2.0, float("nan"), float("inf"), float("-inf")])
    module(value).backward()
    torch.testing.assert_close(module.p.grad, torch.tensor([2.0, 0.0, 1.0, -1.0]))


def test_default_monitor_is_readonly_and_does_not_mask_nan() -> None:
    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.p = nn.Parameter(torch.ones(3))

        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return (self.p * value).sum()

    module = Tiny()
    monitor = GradientFlowMonitor(module, enabled=True)
    assert len(monitor._hooks) == 0
    value = torch.tensor([1.0, float("nan"), 2.0])
    module(value).backward()
    assert torch.isnan(module.p.grad[1])


def test_finite_grad_is_clamped_to_bound() -> None:
    from fractal_curve_vit.core.constants import GRAD_CLAMP_BOUND

    grad = torch.tensor([-30.0, -20.0, 0.5, 20.0, 40.0])
    torch.testing.assert_close(
        sanitize_grad(grad),
        torch.tensor([-GRAD_CLAMP_BOUND, -20.0, 0.5, 20.0, GRAD_CLAMP_BOUND]),
    )
