"""Transformer block 的残差门。"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.constants import MAX_LEVEL_CAPACITY
from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
from fractal_curve_vit.models.transformer_block import FractalTransformerBlock


def _spec():
    return derive_static_spec(
        FractalViTConfig(dim=32, heads=1, dim_head=32, num_classes=2, depth=1, override_mlp_dim=64)
    )


class _Levels:
    def __init__(self, depths: torch.Tensor, level_capacity: int = MAX_LEVEL_CAPACITY) -> None:
        self.depths = depths
        self.paths = torch.zeros(*depths.shape, level_capacity, dtype=torch.long)
        self.data = depths


def test_residual_uses_one_sigmoid_gate_and_skips_ffn_norm() -> None:
    torch.manual_seed(0)
    block = FractalTransformerBlock(dim=32, heads=1, dim_head=32, static_spec=_spec())
    block.eval()
    with torch.no_grad():
        block._residual_gate.weight.zero_()
        block._residual_gate.weight[1, 0] = 2.0
    x = torch.randn(1, 2, 32)
    depths = torch.tensor([[1, -1]])
    levels = _Levels(depths)
    with torch.no_grad():
        got = block(x, levels)
        gate = torch.sigmoid(block._residual_gate(depths.clamp(0, MAX_LEVEL_CAPACITY)))
        hidden = block.attention(block.norm1(x), levels)
        mid = x + hidden * gate
        expected = mid + block.ff(mid) * gate
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    assert float(gate[0, 0]) == torch.sigmoid(torch.tensor(2.0))
    assert float(gate[0, 1]) == 0.5


def test_missing_levels_uses_depth_zero_gate() -> None:
    torch.manual_seed(1)
    block = FractalTransformerBlock(dim=32, heads=1, dim_head=32, static_spec=_spec())
    block.eval()
    with torch.no_grad():
        block._residual_gate.weight.zero_()
        block._residual_gate.weight[0, 0] = -1.0
    x = torch.randn(1, 3, 32)
    with torch.no_grad():
        got = block(x)
        gate = torch.sigmoid(block._residual_gate.weight[0])
        hidden = block.attention(block.norm1(x))
        mid = x + hidden * gate
        expected = mid + block.ff(mid) * gate
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_zero_init_gate_is_one_half() -> None:
    block = FractalTransformerBlock(dim=32, heads=1, dim_head=32, static_spec=_spec())
    assert torch.equal(block._residual_gate.weight, torch.zeros_like(block._residual_gate.weight))
    assert float(torch.sigmoid(block._residual_gate.weight.detach()[0])) == 0.5
