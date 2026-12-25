"""主模型分类头的文档契约。

    features = pool(transformer(tokens))
    logits = clamp(head(features), -10, 10) * alpha

``cls`` 取槽位 0。``transformer_tokens = x[:, 1:]``。``mean`` 只平均 ``depth >= 0`` 的 token。
先钳制再乘 alpha：alpha=2 时，6 可以变成 12，不能先乘再钳回 10。
热路径不把深度直方图同步成 Python float。
"""

from __future__ import annotations

from pathlib import Path

import torch

from fractal_curve_vit.core.constants import LOGIT_CLAMP_BOUND, MAX_LEVEL_CAPACITY
from fractal_curve_vit.core.contract import FractalViTConfig
from fractal_curve_vit.models.fractal_vit import FractalCurveViT, LogitsClamp


class _Levels:
    def __init__(self, depths: torch.Tensor, max_level: int = MAX_LEVEL_CAPACITY) -> None:
        self.depths = depths
        self.paths = torch.zeros(*depths.shape, max_level, dtype=torch.long)
        self.data = depths


def test_clamp_bound_is_ten() -> None:
    assert LOGIT_CLAMP_BOUND == 10.0
    layer = LogitsClamp()
    x = torch.tensor([-12.0, -10.0, 0.5, 10.0, 50.0])
    got = layer(x)
    torch.testing.assert_close(got, torch.tensor([-10.0, -10.0, 0.5, 10.0, 10.0]))


def test_cls_pool_and_clamp_before_alpha() -> None:
    torch.manual_seed(0)
    model = FractalCurveViT(
        FractalViTConfig(
            dim=32,
            heads=1,
            dim_head=32,
            override_mlp_dim=64,
            num_classes=3,
            depth=1,
            pool="cls",
            use_final_norm=False,
        )
    )
    model.eval()
    with torch.no_grad():
        model.alpha_modulator.logit_scale = 2.0
        model.head.weight.zero_()
        model.head.bias.copy_(torch.tensor([6.0, -12.0, 0.25]))
        for block in model.blocks:
            block.attention.qkv.weight.zero_()
            block.attention.qkv.bias.zero_()
            block.attention.proj.weight.zero_()
            block.attention.proj.bias.zero_()
            block.ff.swiglu.w_gate.weight.zero_()
            block.ff.swiglu.w_gate.bias = None
    tokens = torch.randn(2, 4, 32)
    levels = _Levels(torch.tensor([[0, 1, -1, 2], [1, 1, 0, -1]]))
    stats = model(tokens, levels)
    torch.testing.assert_close(stats.features, tokens[:, 0], atol=1e-5, rtol=1e-5)
    expected = torch.tensor([12.0, -20.0, 0.5]).expand(2, 3)
    torch.testing.assert_close(stats.logits, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(stats.transformer_tokens, tokens[:, 1:], atol=1e-5, rtol=1e-5)
    assert stats.num_tokens.dtype == torch.long
    assert torch.equal(stats.num_tokens, torch.tensor([2, 2]))
    assert stats.depth_distribution == {}


def test_mean_pool_ignores_padding() -> None:
    model = FractalCurveViT(
        FractalViTConfig(
            dim=4,
            heads=1,
            dim_head=4,
            override_mlp_dim=64,
            num_classes=2,
            depth=0,
            pool="mean",
            rope_mode="none",
            use_final_norm=False,
        )
    )
    tokens = torch.tensor([[[999.0, 999.0, 0.0, 0.0], [1.0, 3.0, 0.0, 0.0], [5.0, 7.0, 0.0, 0.0], [100.0, 100.0, 0.0, 0.0]]])
    levels = _Levels(torch.tensor([[0, 1, 2, -1]]), max_level=2)
    # depth=0 model has no blocks, but dim_head 16 and dim 4 are inconsistent for a block.
    # This test uses depth=0 so the block constraint is not constructed.
    stats = model(tokens, levels)
    torch.testing.assert_close(stats.features, torch.tensor([[3.0, 5.0, 0.0, 0.0]]))


def test_no_host_sync_in_model() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    source = (repo_root / "src/fractal_curve_vit/models/fractal_vit.py").read_text(encoding="utf-8")
    assert ".item()" not in source
    assert "torch._dynamo.disable" not in source
