"""模型热路径零图断裂（文档 P0 / §3）。

文档把消除 torch.compile 图断裂列为 P0。用 torch._dynamo.explain 断言
RoPE、注意力、transformer block、整模型 token-forward 的
graph_break_count == 0 且至少进入 1 个图。

这是 GPU 友好的核心证据：热路径无 Python 张量控制流、无 host 同步、
无 @torch._dynamo.disable。
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from fractal_curve_vit.core.levels_info import LevelsInfo
from fractal_curve_vit.models.fractal_rope import DirectionAwareSubspacedRoPE
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.models.manifold_attention import (
    ManifoldNativeAttention,
    attention_mask_from_depths,
)
from fractal_curve_vit.models.transformer_block import FractalTransformerBlock


def _breaks(fn, *args) -> tuple[int, int]:
    torch._dynamo.reset()
    exp = torch._dynamo.explain(fn)(*args)
    return exp.graph_break_count, exp.graph_count


def _levels(batch: int, length: int, max_level: int) -> LevelsInfo:
    data = torch.randint(0, 4, (batch, length, max_level + 1))
    data[..., -1] = torch.randint(0, max_level + 1, (batch, length))
    return LevelsInfo(data, max_level=max_level)


def test_rope_forward_has_no_graph_break() -> None:
    torch.manual_seed(0)
    rope = DirectionAwareSubspacedRoPE(dim=16, max_level=2).eval()
    x = torch.randn(1, 1, 4, 16)
    lv = _levels(1, 4, 2)
    breaks, graphs = _breaks(rope, x, lv)
    assert breaks == 0
    assert graphs >= 1


def test_attention_forward_has_no_graph_break() -> None:
    torch.manual_seed(0)
    attn = ManifoldNativeAttention(dim=16, heads=1, dim_head=16, max_level=2).eval()
    x = torch.randn(1, 4, 16)
    lv = _levels(1, 4, 2)
    breaks, graphs = _breaks(attn, x, lv)
    assert breaks == 0
    assert graphs >= 1


def test_block_with_levels_has_no_graph_break() -> None:
    torch.manual_seed(0)
    blk = FractalTransformerBlock(
        dim=16, heads=1, dim_head=16, mlp_dim=64, max_level=2
    ).eval()
    x = torch.randn(1, 4, 16)
    lv = _levels(1, 4, 2)
    breaks, graphs = _breaks(blk, x, lv)
    assert breaks == 0
    assert graphs >= 1


def test_full_model_token_forward_has_no_graph_break() -> None:
    torch.manual_seed(0)
    model = FractalCurveViT(
        dim=16, heads=1, dim_head=16, num_classes=2, depth=2, max_level=2
    ).eval()
    x = torch.randn(1, 4, 16)
    lv = _levels(1, 4, 2)
    mask = attention_mask_from_depths(lv.depths)
    breaks, graphs = _breaks(model, x, lv, mask)
    assert breaks == 0
    assert graphs >= 1


def test_full_model_lca_and_pattern_plugin_have_no_graph_break() -> None:
    torch.manual_seed(0)
    model = FractalCurveViT(
        dim=16,
        heads=1,
        dim_head=16,
        num_classes=2,
        depth=2,
        max_level=2,
        use_lca_bias=True,
        use_pattern_plugin=True,
    ).eval()
    x = torch.randn(1, 4, 16)
    lv = _levels(1, 4, 2)
    mask = attention_mask_from_depths(lv.depths)
    breaks, graphs = _breaks(model, x, lv, mask)
    assert breaks == 0
    assert graphs >= 1


def test_splitters_encoder_aux_and_softplus_have_no_graph_break() -> None:
    from fractal_curve_vit.core.curve_hilbert import HilbertCurve
    from fractal_curve_vit.core.measure_auxiliary_loss import R12AuxLoss
    from fractal_curve_vit.core.numerical_stability import SafeSoftplus
    from fractal_curve_vit.models.alpha_modulator import AlphaModulator
    from fractal_curve_vit.models.hilbert_entmax import HilbertOrderedEntmaxSplitter
    from fractal_curve_vit.models.hilbert_splitter import HilbertOptimalSplitter
    from fractal_curve_vit.models.pattern_encoder import HilbertPatternEncoder
    from fractal_curve_vit.models.swiglu import SwiGLUFFN

    order = torch.arange(16).expand(2, -1)
    assert _breaks(lambda gx, gy: HilbertCurve.xy_to_d_batch(8, gx, gy), torch.arange(8), torch.arange(8))[0] == 0
    assert _breaks(R12AuxLoss(), torch.randn(8), torch.randn(8), torch.tensor([0.5, 0.3, 0.2]))[0] == 0
    assert _breaks(SafeSoftplus(), torch.randn(8))[0] == 0
    assert _breaks(AlphaModulator().eval(), torch.tensor([0.5, 1.5]), 2.0)[0] == 0
    assert _breaks(SwiGLUFFN(dim=16, hidden_dim=32).eval(), torch.randn(2, 8, 16))[0] == 0
    assert _breaks(HilbertPatternEncoder(dim=16).eval(), torch.randn(2, 16, 16), order)[0] == 0
    assert _breaks(
        lambda s, o: HilbertOptimalSplitter().eval()(s, hard=True, hilbert_order=o),
        torch.randn(2, 16),
        order,
    )[0] == 0
    assert _breaks(
        lambda f, o, d: HilbertOrderedEntmaxSplitter(8).eval()(f, o, d, 4),
        torch.randn(2, 16, 8),
        order,
        torch.ones(2, 16, dtype=torch.long),
    )[0] == 0


def test_full_model_adaptive_and_scored_have_no_graph_break() -> None:
    from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed

    torch.manual_seed(0)
    images = torch.randn(2, 3, 32, 32)

    for splitter_type in ("h1ss", "uniform"):
        embed = HilbertNativePatchEmbed(
            channels=3, dim=32, base_patch_size=4, max_level=4, conv_layers=1, use_batch_norm=False
        )
        model = FractalCurveViT(
            dim=32,
            heads=1,
            dim_head=32,
            num_classes=4,
            depth=2,
            max_level=4,
            patch_embed=embed,
            splitter_type=splitter_type,
            cand_min_level=1,
            cand_max_level=2,
            num_tokens_k=8 if splitter_type == "h1ss" else None,
            uniform_grid_level=2 if splitter_type == "uniform" else None,
            use_lca_bias=True,
            use_pattern_plugin=True,
            use_value_ste_gate=(splitter_type == "h1ss"),
        )
        for is_train in (False, True):
            model.train(is_train)
            breaks, graphs = _breaks(model.forward_image_adaptive, images)
            assert breaks == 0, f"{splitter_type} train={is_train} breaks={breaks}"
            assert graphs >= 1

    # forward_scored 零图断裂
    embed_s = HilbertNativePatchEmbed(
        channels=3, dim=16, base_patch_size=4, max_level=2, conv_layers=1, use_batch_norm=False
    )
    model_s = FractalCurveViT(
        dim=16, heads=1, dim_head=16, num_classes=2, depth=1, max_level=2, patch_embed=embed_s
    ).eval()
    boxes = torch.stack(
        [torch.tensor([i * 2, 0, i * 2 + 2, 2], dtype=torch.float32) for i in range(12)]
    ).unsqueeze(0).expand(2, -1, -1).contiguous()
    depths = torch.full((2, 12), 2, dtype=torch.long)
    scores = torch.randn(2, 12)
    breaks, graphs = _breaks(model_s.forward_scored, images, boxes, depths, scores)
    assert breaks == 0
    assert graphs >= 1
