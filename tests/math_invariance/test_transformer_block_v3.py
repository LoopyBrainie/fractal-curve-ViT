"""Transformer block 的残差门。

文档公式::

    h = Attn(LayerNorm(x))
    x = x + DropPath(h · σ(E[clamp(depth, 0, L)]))
    x = x + DropPath(FFN(x) · σ(E[clamp(depth, 0, L)]))

FFN 前不再加一层 LayerNorm。没有 levels 时，门是 σ(E[0])。
旧注释里的 ``sigmoid * 2`` 不在这份公式里。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.models.transformer_block import FractalTransformerBlock


class _Levels:
    def __init__(self, depths: torch.Tensor, max_level: int = 2) -> None:
        self.depths = depths
        self.paths = torch.zeros(*depths.shape, max_level, dtype=torch.long)
        self.data = depths


def test_residual_uses_one_sigmoid_gate_and_skips_ffn_norm() -> None:
    torch.manual_seed(0)
    block = FractalTransformerBlock(dim=16, heads=1, dim_head=16, mlp_dim=32, max_level=2)
    block.eval()
    with torch.no_grad():
        block._residual_gate.weight.zero_()
        block._residual_gate.weight[1, 0] = 2.0
    x = torch.randn(1, 2, 16)
    depths = torch.tensor([[1, -1]])
    levels = _Levels(depths)
    with torch.no_grad():
        got = block(x, levels)
        gate = torch.sigmoid(block._residual_gate(depths.clamp(0, 2)))
        hidden = block.attention(block.norm1(x), levels)
        mid = x + hidden * gate
        expected = mid + block.ff(mid) * gate
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)
    assert float(gate[0, 0]) == torch.sigmoid(torch.tensor(2.0))
    assert float(gate[0, 1]) == 0.5


def test_missing_levels_uses_depth_zero_gate() -> None:
    torch.manual_seed(1)
    block = FractalTransformerBlock(dim=16, heads=1, dim_head=16, mlp_dim=32, max_level=2)
    block.eval()
    with torch.no_grad():
        block._residual_gate.weight.zero_()
        block._residual_gate.weight[0, 0] = -1.0
    x = torch.randn(1, 3, 16)
    with torch.no_grad():
        got = block(x)
        gate = torch.sigmoid(block._residual_gate.weight[0])
        hidden = block.attention(block.norm1(x))
        mid = x + hidden * gate
        expected = mid + block.ff(mid) * gate
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_zero_init_gate_is_one_half() -> None:
    block = FractalTransformerBlock(dim=16, heads=1, dim_head=16, mlp_dim=32, max_level=2)
    assert torch.equal(block._residual_gate.weight, torch.zeros_like(block._residual_gate.weight))
    assert float(torch.sigmoid(block._residual_gate.weight.detach()[0])) == 0.5
