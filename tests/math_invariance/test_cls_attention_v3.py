"""CLS 深度注意力诊断。

    A_depth(d) = Σ_{j: depth(j)=d} A[0, j]
    link_broken = A_depth(0) < 0.20

padding 的 depth < 0 不进入任何深度桶。计算不在注意力 forward 里，也不做 host sync。
"""

from __future__ import annotations

from pathlib import Path

import torch

from fractal_curve_vit.utils.cls_attention import (
    CLSAttentionTracker,
    compute_cls_depth_attention,
)


def test_depth_mass_is_sum_of_cls_row() -> None:
    attention = torch.tensor([[
        [0.05, 0.15, 0.25, 0.55],
        [0.10, 0.10, 0.40, 0.40],
        [0.20, 0.20, 0.30, 0.30],
        [0.00, 0.00, 0.00, 1.00],
    ]])
    depths = torch.tensor([[0, 1, 0, 2]])
    result = compute_cls_depth_attention(attention, depths, max_level=2)
    torch.testing.assert_close(result.depth_mass, torch.tensor([[0.30, 0.15, 0.55]]))
    assert torch.equal(result.link_broken, torch.tensor([False]))


def test_threshold_and_padding() -> None:
    attention = torch.tensor([[[0.10, 0.90]]])
    depths = torch.tensor([[0, -1]])
    result = compute_cls_depth_attention(attention, depths, max_level=1, threshold=0.20)
    torch.testing.assert_close(result.depth_mass, torch.tensor([[0.10, 0.0]]))
    assert torch.equal(result.link_broken, torch.tensor([True]))


def test_history_is_a_preallocated_buffer() -> None:
    tracker = CLSAttentionTracker(max_level=1, capacity=3)
    assert tracker.depth0_history.shape == (3,)
    attention = torch.tensor([[[0.10, 0.90]]])
    depths = torch.tensor([[0, 1]])
    tracker.record(attention, depths)
    tracker.record(torch.tensor([[[0.40, 0.60]]]), depths)
    torch.testing.assert_close(tracker.depth0_history[:2], torch.tensor([0.10, 0.40]))
    tracker.diagnostics["depth0"]
    assert tracker._filled is not False


def test_attention_hot_path_does_not_compute_it() -> None:
    source = Path(
        "/home/brra1n0/myProject/fractal-curve-ViT/src/fractal_curve_vit/models/manifold_attention.py"
    ).read_text()
    tracker = Path(
        "/home/brra1n0/myProject/fractal-curve-ViT/src/fractal_curve_vit/utils/cls_attention.py"
    ).read_text()
    assert "compute_cls_depth_attention" not in source
    assert "torch._dynamo.disable" not in tracker
    assert "mean(dim=1)" not in tracker
    assert ".item()" not in tracker
