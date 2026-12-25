"""Utils 与 Training 模块验收测试。

覆盖：
1. CLSAttentionTracker：
   - diagnostics 始终返回最新记录槽位（非恒定读槽位 0）。
   - B > 1 时写入批次均值 depth_mass.mean(dim=0)。
   - attention.requires_grad_(True) 时已 detach，不报 in-place/graph-retained 错误。
2. LazyDiagnostics：
   - _fill_lazy_diagnostics 填充空字典 {} 时只触发 1 次。
3. ShapeStabilizer：
   - pad_coordinates 保持输入 dtype（bfloat16 / float16 / float64）。
   - docstring 与实际默认桶 {128..8192} / max_bucket=8192 一致。
4. GradientFlowMonitor：
   - 0-numel 梯度不崩溃；record() 不含 .item()。
5. NaNGuard：
   - 健康步只做单次批量 finite 检查（而非 2 * num_params 次 .item() 同步）。
   - 非健康步仍精确分类 nan_count / inf_count / issue_count。
6. training.py：
   - GradScaler 参数常量与 configure_cuda() 安全性。
"""

from __future__ import annotations

import inspect

import pytest
import torch
from torch import nn

from fractal_curve_vit.core.constants import (
    GRAD_SCALER_BACKOFF_FACTOR,
    GRAD_SCALER_GROWTH_INTERVAL,
    GRAD_SCALER_INIT_SCALE,
)
from fractal_curve_vit.training import (
    configure_cuda,
    fractal_grad_scaler,
)
from fractal_curve_vit.utils.cls_attention import CLSAttentionTracker
from fractal_curve_vit.utils.gradient_monitor import GradientFlowMonitor
from fractal_curve_vit.utils.lazy_diagnostics import LazyDiagnostics
from fractal_curve_vit.utils.nan_guard import NaNGuard
from fractal_curve_vit.utils.shape_stabilizer import ShapeStabilizer


def test_cls_tracker_returns_latest_slot_mean_and_detaches() -> None:
    tracker = CLSAttentionTracker(max_level=1, capacity=3, threshold=0.20)
    depths = torch.tensor([[0, 1], [0, 1]])
    attn1 = torch.tensor([[[0.10, 0.90]], [[0.10, 0.90]]], requires_grad=True)
    attn2 = torch.tensor([[[0.30, 0.70]], [[0.50, 0.50]]], requires_grad=True)

    tracker.record(attn1, depths)
    # 确保未挂接计算图，可继续 backward
    attn1.sum().backward()
    torch.testing.assert_close(tracker.diagnostics["depth0"], torch.tensor(0.10))
    assert bool(tracker.diagnostics["link_broken"]) is True

    tracker.record(attn2, depths)
    # 最新写入的是 batch 均值 (0.30 + 0.50) / 2 = 0.40
    torch.testing.assert_close(tracker.diagnostics["depth0"], torch.tensor(0.40))
    assert bool(tracker.diagnostics["link_broken"]) is False


def test_lazy_diagnostics_caches_empty_dict_once() -> None:
    class _EmptyModel:
        def __init__(self) -> None:
            self.calls = 0

        def _fill_lazy_diagnostics(self, target: LazyDiagnostics) -> None:
            self.calls += 1
            target._filled = {}

    model = _EmptyModel()
    diag = LazyDiagnostics(model)
    assert bool(diag) is False
    assert diag.get("missing") is None
    assert ("missing" in diag) is False
    assert model.calls == 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float64])
def test_shape_stabilizer_pad_coordinates_preserves_dtype(dtype: torch.dtype) -> None:
    stab = ShapeStabilizer()
    coords = torch.randn(2, 4, 2, dtype=dtype)
    levels = torch.ones(2, 4, dtype=torch.long)
    padded_c, padded_l = stab.pad_coordinates(coords, levels, torch.tensor(8))
    assert padded_c.dtype == dtype
    assert padded_c.shape == (2, 8192, 2)
    assert padded_l.shape == (2, 8192)


def test_gradient_monitor_handles_empty_grad_and_no_item() -> None:
    src = inspect.getsource(GradientFlowMonitor.record)
    assert ".item()" not in src

    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 0))
    model[0].weight.grad = torch.ones_like(model[0].weight)
    model[1].weight.grad = torch.empty_like(model[1].weight)
    mon = GradientFlowMonitor(model, enabled=False)
    mon.record()
    assert int(mon.total_samples) == 1


def test_nan_guard_batched_healthy_check_minimizes_syncs(monkeypatch: pytest.MonkeyPatch) -> None:
    model = nn.Sequential(*[nn.Linear(4, 4) for _ in range(10)])
    for p in model.parameters():
        p.grad = torch.zeros_like(p)

    orig_item = torch.Tensor.item
    calls = 0

    def counting_item(self: torch.Tensor):
        nonlocal calls
        calls += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "item", counting_item)
    guard = NaNGuard(model, skip_on_nan=True)
    assert guard.is_healthy(torch.tensor(1.0)) is True
    # 1 次 loss + 1 次批量梯度检查 = 2（而非 1 + 2*20 = 41）
    assert calls <= 2


def test_nan_guard_still_classifies_nan_and_inf() -> None:
    model = nn.Sequential(nn.Linear(2, 2, bias=False), nn.Linear(2, 2, bias=False))
    model[0].weight.grad = torch.zeros_like(model[0].weight)
    model[1].weight.grad = torch.tensor([[float("inf"), 0.0], [0.0, 0.0]])
    guard = NaNGuard(model, skip_on_nan=True)
    assert guard.is_healthy(torch.tensor(1.0)) is False
    assert guard.inf_count == 1
    assert guard.nan_count == 0
    assert guard.issue_count == 1

    model[1].weight.grad = torch.tensor([[float("nan"), 0.0], [0.0, 0.0]])
    assert guard.is_healthy(torch.tensor(1.0)) is False
    assert guard.nan_count == 1
    assert guard.issue_count == 2


def test_training_helpers_match_documented_constants() -> None:
    assert GRAD_SCALER_INIT_SCALE == 2048.0
    assert GRAD_SCALER_GROWTH_INTERVAL == 500
    assert GRAD_SCALER_BACKOFF_FACTOR == 0.5
    assert fractal_grad_scaler(enabled=False) is None
    scaler = fractal_grad_scaler(enabled=True, device="cpu")
    assert scaler is not None
    configure_cuda()
