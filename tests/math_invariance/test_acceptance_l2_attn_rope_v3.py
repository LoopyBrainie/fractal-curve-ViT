"""L2 路径、RoPE 与流形注意力验收测试。

覆盖：
1. LCA 变深度语义与 CLS 对称性（fractal_path.py）。
2. Cartesian2DRoPE 混合精度 BF16/FP16 返回原 dtype 且内部 FP32 旋转保持模长（fractal_rope.py）。
3. DirectionAwareSubspacedRoPE 初始化整除校验、AMP 安全、诊断 hook 无动态布尔索引（fractal_rope.py）。
4. ManifoldNativeAttention BF16 + lca_bias + bool mask 端到端前反向不崩溃、空序列 mask 安全、零图断裂（manifold_attention.py）。
"""

from __future__ import annotations

import inspect

import pytest
import torch

from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
from fractal_curve_vit.core.levels_info import LevelsInfo
from fractal_curve_vit.models.fractal_path import common_ancestor_depth, lca_attention_bias
from fractal_curve_vit.models.fractal_rope import (
    Cartesian2DRoPE,
    DirectionAwareSubspacedRoPE,
)
from fractal_curve_vit.models.manifold_attention import (
    ManifoldNativeAttention,
    attention_mask_from_depths,
)


def _explain(fn, *args) -> tuple[int, int]:
    torch._dynamo.reset()
    exp = torch._dynamo.explain(fn)(*args)
    return exp.graph_break_count, exp.graph_count


def test_lca_respects_depths_and_is_symmetric_for_cls() -> None:
    # token 0: CLS (depth=0, path=[0,0,0,0])
    # token 1: quad 0 (depth=1, path=[0,0,0,0])
    # token 2: quad 1 (depth=1, path=[1,0,0,0])
    # token 3: quad 2 (depth=1, path=[2,0,0,0])
    # token 4: quad 2 again (depth=1, path=[2,0,0,0])
    # token 5: padding (depth=-1, path=[2,0,0,0])
    paths = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [2, 0, 0, 0],
            [2, 0, 0, 0],
            [2, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    depths = torch.tensor([0, 1, 1, 1, 1, -1], dtype=torch.long)

    # 向后兼容：不传 depths 时仍比较全路径
    raw_full = common_ancestor_depth(paths)
    assert raw_full[3, 4] == 4
    assert raw_full[0, 1] == 4

    # 传 depths 时只比较有效前缀
    raw_d = common_ancestor_depth(paths, depths=depths)
    assert raw_d[3, 4] == 1
    assert raw_d[0, 1] == 0
    assert raw_d[0, 2] == 0
    assert raw_d[0, 3] == 0
    assert torch.all(raw_d[5, :] == 0)
    assert torch.all(raw_d[:, 5] == 0)

    bias = lca_attention_bias(paths, depths=depths)
    assert bias.shape == (1, 1, 6, 6)
    assert torch.all(bias[0, 0, 0, :] == 0)
    assert torch.all(bias[0, 0, :, 0] == 0)
    assert bias[0, 0, 3, 4] == 1.0
    assert torch.all(bias[0, 0, 5, :] == 0)
    assert torch.all(bias[0, 0, :, 5] == 0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cartesian_rope_preserves_input_dtype_and_modulus(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    rope = Cartesian2DRoPE(dim=8, theta=1000.0)
    coords = torch.tensor([[[0.2, 0.9], [-0.4, 0.1], [0.0, -1.0]]], dtype=dtype)
    cos_t, sin_t = rope(coords)
    q = torch.randn(2, 2, 3, 8, dtype=dtype)
    k = torch.randn(2, 2, 3, 8, dtype=dtype)
    q_rot, k_rot = rope.apply_rotation(q, k, cos_t, sin_t)
    assert q_rot.dtype == dtype
    assert k_rot.dtype == dtype
    torch.testing.assert_close(
        q_rot.float().norm(dim=-1),
        q.float().norm(dim=-1),
        atol=5e-2 if dtype == torch.bfloat16 else 1e-2,
        rtol=5e-2 if dtype == torch.bfloat16 else 1e-2,
    )


def test_direction_aware_rope_init_validates_divisibility() -> None:
    with pytest.raises(ValueError):
        DirectionAwareSubspacedRoPE(dim=48, level_capacity=7)
    with pytest.raises(ValueError):
        DirectionAwareSubspacedRoPE(dim=16, level_capacity=0)
    with pytest.raises(ValueError):
        DirectionAwareSubspacedRoPE(dim=4, level_capacity=8)


def test_direction_aware_rope_autocast_fp32_rotation() -> None:
    torch.manual_seed(0)
    rope = DirectionAwareSubspacedRoPE(dim=16, level_capacity=2).eval()
    data = torch.tensor([[[1, 0, 1], [2, 1, 2]]], dtype=torch.long)
    lv = LevelsInfo(data, max_level=2)
    x = torch.randn(1, 2, 2, 16, dtype=torch.bfloat16)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = rope(x, lv)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()


def test_direction_aware_rope_diagnostics_hook_avoids_dynamic_bool_index() -> None:
    src = inspect.getsource(DirectionAwareSubspacedRoPE._diagnostics_forward_hook)
    assert "theta[nonzero_mask]" not in src

    torch.manual_seed(0)
    rope = DirectionAwareSubspacedRoPE(dim=16, level_capacity=2).train()
    rope.enable_diagnostics(True)
    data = torch.tensor([[[1, 0, 1], [2, 1, 0]]], dtype=torch.long)
    lv = LevelsInfo(data, max_level=2)
    x = torch.randn(1, 2, 2, 16)
    _ = rope(x, lv)
    stats = rope.embed_output
    assert "rotation/angle_mean" in stats
    assert "rotation/angle_std" in stats
    assert "rotation/zero_angle_count" in stats
    assert 0.0 <= stats["rotation/zero_angle_count"] <= 1.0


def test_manifold_attention_bf16_with_lca_bias_and_bool_mask() -> None:
    torch.manual_seed(0)
    spec = derive_static_spec(
        FractalViTConfig(dim=32, heads=1, dim_head=32, num_classes=2, rope_mode="dual")
    )
    attn = ManifoldNativeAttention(dim=32, heads=1, dim_head=32, static_spec=spec).to(torch.bfloat16)
    attn.train()
    x = torch.randn(1, 4, 32, dtype=torch.bfloat16, requires_grad=True)
    data = torch.randint(0, 4, (1, 4, spec.level_capacity + 1), dtype=torch.long)
    data[..., -1] = torch.tensor([[0, 1, 2, -1]])
    lv = LevelsInfo(data, max_level=spec.level_capacity)
    mask = attention_mask_from_depths(lv.depths)
    bias = lca_attention_bias(lv.paths, depths=lv.depths)  # float32
    out = attn(x, lv, mask, bias)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    out.float().sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for p in attn.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_attention_mask_from_depths_handles_empty_sequence() -> None:
    depths = torch.empty(2, 0, dtype=torch.long)
    mask = attention_mask_from_depths(depths)
    assert mask.shape == (2, 1, 1, 0)
    assert mask.dtype == torch.bool


def test_manifold_attention_with_lca_and_mask_has_no_graph_break() -> None:
    spec = derive_static_spec(
        FractalViTConfig(dim=32, heads=1, dim_head=32, num_classes=2, rope_mode="dual")
    )
    attn = ManifoldNativeAttention(dim=32, heads=1, dim_head=32, static_spec=spec).eval()
    x = torch.randn(1, 4, 32)
    data = torch.randint(0, 4, (1, 4, spec.level_capacity + 1), dtype=torch.long)
    data[..., -1] = torch.tensor([[0, 1, 2, -1]])
    lv = LevelsInfo(data, max_level=spec.level_capacity)
    mask = attention_mask_from_depths(lv.depths)
    bias = lca_attention_bias(lv.paths, depths=lv.depths)
    breaks, graphs = _explain(attn, x, lv, mask, bias)
    assert breaks == 0
    assert graphs >= 1
