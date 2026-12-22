"""HilbertPatternEncoder。

    t̃ = Tokens[σ_H]
    f^(w) = DepthwiseSeparableConv1D_w(t̃)
    f = scale · Fusion([f^(3), f^(7), f^(15)])

输出散回原 token 序。默认窗口是 (3, 7, 15)。Hilbert 相邻点的欧氏距离不超过 √2，
所以这条 1D 卷积对应 2D 邻域。
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from fractal_curve_vit.core.curve_hilbert import HilbertCurve
from fractal_curve_vit.models.pattern_encoder import HilbertPatternEncoder


def test_default_windows_and_depthwise_groups() -> None:
    encoder = HilbertPatternEncoder(dim=8)
    assert encoder.window_sizes == (3, 7, 15)
    assert torch.equal(encoder.scale, torch.ones(1))
    assert len(encoder.convs) == 3
    for conv, width in zip(encoder.convs, (3, 7, 15), strict=True):
        depthwise, pointwise = conv
        assert depthwise.groups == 8
        assert depthwise.kernel_size == (width,)
        assert pointwise.kernel_size == (1,)


def test_identity_branch_is_invariant_to_order() -> None:
    torch.manual_seed(0)
    encoder = HilbertPatternEncoder(dim=4, window_sizes=(3,), out_dim=4, dropout=0.0)
    encoder.eval()
    with torch.no_grad():
        depthwise, pointwise = encoder.convs[0]
        depthwise.weight.zero_()
        depthwise.bias.zero_()
        depthwise.weight[:, 0, 1] = 1.0
        pointwise.weight.zero_()
        pointwise.bias.zero_()
        for channel in range(4):
            pointwise.weight[channel, channel, 0] = 1.0
        encoder.fusion.weight.zero_()
        encoder.fusion.bias.zero_()
        encoder.fusion.weight[:, :4] = torch.eye(4)
    tokens = torch.randn(2, 5, 4)
    order = torch.tensor([2, 0, 4, 1, 3])
    with torch.no_grad():
        got = encoder(tokens, order)
    torch.testing.assert_close(got, tokens, atol=1e-5, rtol=1e-5)


def test_scale_multiplies_fused_output() -> None:
    encoder = HilbertPatternEncoder(dim=4, window_sizes=(3,), out_dim=4)
    encoder.eval()
    tokens = torch.randn(1, 4, 4)
    order = torch.arange(4)
    with torch.no_grad():
        encoder.scale.fill_(1.0)
        base = encoder(tokens, order)
        encoder.scale.fill_(2.0)
        scaled = encoder(tokens, order)
    torch.testing.assert_close(scaled, base * 2, atol=1e-5, rtol=1e-5)


def test_hilbert_neighbors_are_local() -> None:
    n = 8
    ys, xs = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    distance = HilbertCurve.xy_to_d_batch(n, xs.reshape(-1), ys.reshape(-1))
    order = torch.argsort(distance)
    path_x = xs.reshape(-1)[order]
    path_y = ys.reshape(-1)[order]
    steps = torch.sqrt((path_x[1:] - path_x[:-1]) ** 2 + (path_y[1:] - path_y[:-1]) ** 2)
    assert float(steps.max()) <= math.sqrt(2) + 1e-6


def test_no_host_sync() -> None:
    source = Path(
        "/home/brra1n0/myProject/fractal-curve-ViT/src/fractal_curve_vit/models/pattern_encoder.py"
    ).read_text()
    assert ".item()" not in source
    assert "torch._dynamo.disable" not in source
    assert "assert " not in source
