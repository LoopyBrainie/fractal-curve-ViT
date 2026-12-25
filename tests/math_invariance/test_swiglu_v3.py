"""SwiGLU 前馈 — 数学不变性与 64 对齐 fail-fast 校验。"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from fractal_curve_vit.models.swiglu import (
    AdaptiveFractalFeedForward,
    SwiGLUFFN,
    align_hidden_dim,
)


def _manual_swiglu(module: SwiGLUFFN, x: torch.Tensor) -> torch.Tensor:
    gate = F.silu(F.linear(x, module.w_gate.weight, module.w_gate.bias))
    value = F.linear(x, module.w_value.weight, module.w_value.bias)
    return F.linear(gate * value, module.w_out.weight, module.w_out.bias)


class TestAlignment:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [(0, 0), (1, 64), (64, 64), (65, 128), (682, 704)],
    )
    def test_align_up_to_64(self, value: int, expected: int) -> None:
        assert align_hidden_dim(value) == expected

    def test_swiglu_rejects_unaligned_hidden_dim(self) -> None:
        with pytest.raises(ValueError, match="TENSOR_CORE_ALIGNMENT"):
            SwiGLUFFN(32, 70, bias=False)
        layer = SwiGLUFFN(32, 128, bias=False)
        assert layer.hidden_dim == 128
        assert layer.w_gate.out_features == 128
        assert layer.w_gate.bias is None


class TestSwiGLUFormula:
    def test_matches_closed_form(self) -> None:
        torch.manual_seed(0)
        layer = SwiGLUFFN(16, 64, dropout=0.0, bias=True)
        layer.eval()
        x = torch.randn(2, 5, 16)
        with torch.no_grad():
            got = layer(x)
            expected = _manual_swiglu(layer, x)
        torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)

    def test_eval_dropout_is_identity(self) -> None:
        torch.manual_seed(1)
        layer = SwiGLUFFN(8, 64, dropout=0.5, bias=False)
        layer.eval()
        x = torch.randn(4, 8)
        with torch.no_grad():
            first = layer(x)
            second = layer(x)
        assert torch.equal(first, second)
        assert first.shape == x.shape

    def test_bias_false_has_no_bias_grad(self) -> None:
        layer = SwiGLUFFN(8, 64, bias=False)
        x = torch.randn(3, 8)
        layer(x).sum().backward()
        assert layer.w_gate.weight.grad is not None
        assert layer.w_gate.bias is None


class TestAdaptiveForward:
    def test_swiglu_is_layernorm_then_ffn_without_residual(self) -> None:
        torch.manual_seed(2)
        block = AdaptiveFractalFeedForward(16, 64, dropout=0.0, ffn_type="swiglu")
        block.eval()
        x = torch.randn(2, 6, 16)
        with torch.no_grad():
            got = block(x)
            expected = block.swiglu(block.norm(x))
        torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)
        assert not torch.allclose(got, x + expected)

    def test_gelu_path_matches_closed_form(self) -> None:
        torch.manual_seed(4)
        block = AdaptiveFractalFeedForward(8, 12, dropout=0.0, ffn_type="gelu", bias=False)
        block.eval()
        x = torch.randn(2, 4, 8)
        linear_up, activation, _drop_up, linear_down, _drop_down = block.main_net
        with torch.no_grad():
            got = block(x)
            hidden = activation(linear_up(block.norm(x)))
            expected = linear_down(hidden)
        torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-6)
        assert isinstance(activation, torch.nn.GELU)
        assert linear_up.out_features == 12


class TestGpuContract:
    def test_forward_source_has_no_host_sync(self) -> None:
        source = (
            Path(__file__).resolve().parents[2]
            / "src/fractal_curve_vit/models/swiglu.py"
        ).read_text(encoding="utf-8")
        assert "torch._dynamo.disable" not in source
        assert ".item()" not in source
        assert "assert " not in source
