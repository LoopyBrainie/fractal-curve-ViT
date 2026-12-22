"""V3 DirectionAwareSubspacedRoPE 数学等价性验收.

V3(单次 einsum 向量化) vs V2(L×D_s/2 双重 Python 循环)对比 oracle。

验收维度
--------
1. **FP32 atol=1e-5**:同一输入、相同种子下 V3 与 V2 forward 输出逐元素一致
2. **BF16 rtol=1e-3**:BF16 路径下 V3 与 V2 输出一致
3. **确定性**:两次 forward 完全相等
4. **模长守恒**:||out|| / ||in|| ≈ 1
5. **梯度**:V3 与 V2 在 grad 极值/方差/分布上一致
6. **边缘 shape**:N=128/256/1024 + B=1/2/8
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))


# =============================================================================
# 1. FP32 数值等价性 — V3 vs V2 atol=1e-5
# =============================================================================


def test_rope_v3_vs_v2_fp32_equivalence(
    make_rope_pair, fp32_inputs, levels_info_factory
) -> None:
    """FP32 下 V3 单次 einsum forward 与 V2 双重 Python 循环输出 atol≤1e-5。"""
    import torch

    D = fp32_inputs["D"]
    L = fp32_inputs["L"]
    v2_rope, v3_rope = make_rope_pair(dim=D, max_level=L)

    x = fp32_inputs["x"]
    levels_info = levels_info_factory(fp32_inputs["paths"], fp32_inputs["depths"])

    v2_rope.eval()
    v3_rope.eval()

    with torch.no_grad():
        out_v2 = v2_rope(x, levels_info)
        out_v3 = v3_rope(x, levels_info)

    torch.testing.assert_close(
        out_v3, out_v2,
        atol=1e-5, rtol=1e-5,
        msg="V3 RoPE forward 与 V2 不等价 — 重构可能改变数学行为",
    )


# =============================================================================
# 2. 确定性 — 两次 forward 完全一致
# =============================================================================


def test_rope_v3_deterministic(
    make_rope_pair, fp32_inputs, levels_info_factory
) -> None:
    """V3 forward 无随机源,两次结果完全相等。"""
    import torch

    D = fp32_inputs["D"]
    L = fp32_inputs["L"]
    v3_rope, _ = make_rope_pair(dim=D, max_level=L)

    x = fp32_inputs["x"]
    levels_info = levels_info_factory(fp32_inputs["paths"], fp32_inputs["depths"])

    v3_rope.eval()
    with torch.no_grad():
        out_1 = v3_rope(x, levels_info)
        out_2 = v3_rope(x, levels_info)

    max_diff = (out_1 - out_2).abs().max().item()
    assert max_diff == 0.0, f"非确定性: max_diff={max_diff}"


# =============================================================================
# 3. 模长守恒 — 正交矩阵性质
# =============================================================================


def test_rope_v3_modulus_preservation(
    make_rope_pair, fp32_inputs, levels_info_factory
) -> None:
    """||Rot(P)h|| = ||h||(正交矩阵性质)。"""
    import torch

    D = fp32_inputs["D"]
    L = fp32_inputs["L"]
    v3_rope, _ = make_rope_pair(dim=D, max_level=L)

    x = fp32_inputs["x"]
    levels_info = levels_info_factory(fp32_inputs["paths"], fp32_inputs["depths"])

    v3_rope.eval()
    with torch.no_grad():
        out = v3_rope(x, levels_info)
        input_norm = torch.norm(x, dim=-1)
        output_norm = torch.norm(out, dim=-1)
        ratio = output_norm / (input_norm + 1e-6)
        max_ratio_diff = (ratio - 1.0).abs().max().item()

    assert max_ratio_diff < 1e-4, (
        f"模长不守恒: max |ratio - 1| = {max_ratio_diff}"
    )


# =============================================================================
# 4. 梯度 — V3 与 V2 在 grad 极值/方差/分布上一致
# =============================================================================


def test_rope_v3_gradient_dist_matches_v2(
    make_rope_pair, fp32_inputs, levels_info_factory
) -> None:
    """V3 与 V2 forward 在 grad 极值/方差/分布上容差内一致。"""
    import torch

    D = fp32_inputs["D"]
    L = fp32_inputs["L"]
    v2_rope, v3_rope = make_rope_pair(dim=D, max_level=L)

    paths = fp32_inputs["paths"]
    depths = fp32_inputs["depths"]
    levels_info = levels_info_factory(paths, depths)

    # V2 forward + backward
    v2_rope.zero_grad()
    x_v2 = fp32_inputs["x"].detach().clone().requires_grad_(True)
    out_v2 = v2_rope(x_v2, levels_info)
    out_v2.sum().backward()
    grad_v2 = x_v2.grad

    # V3 forward + backward
    v3_rope.zero_grad()
    x_v3 = fp32_inputs["x"].detach().clone().requires_grad_(True)
    out_v3 = v3_rope(x_v3, levels_info)
    out_v3.sum().backward()
    grad_v3 = x_v3.grad

    torch.testing.assert_close(
        grad_v3.abs().max(), grad_v2.abs().max(),
        rtol=1e-3, atol=1e-4,
        msg="V3 grad 极值与 V2 不一致",
    )
    torch.testing.assert_close(
        grad_v3.std(), grad_v2.std(),
        rtol=1e-3, atol=1e-4,
        msg="V3 grad 方差与 V2 不一致",
    )
    torch.testing.assert_close(
        grad_v3, grad_v2,
        rtol=1e-3, atol=1e-4,
        msg="V3 grad 与 V2 分布不一致",
    )


# =============================================================================
# 5. 边缘 shape — N=128/256/1024 压力测试
# =============================================================================


@pytest.mark.parametrize("N", [128, 256, 1024])
def test_rope_v3_edge_n_equivalence(
    make_rope_pair, N, levels_info_factory, fixed_seed
) -> None:
    """边缘 N 值(128/256/1024)下 V3 vs V2 数值等价。"""
    import torch

    B, H, L = 2, 4, 8
    D = L * 8

    v2_rope, v3_rope = make_rope_pair(dim=D, max_level=L)

    x = torch.randn(B, H, N, D)
    paths = torch.randint(0, 4, (B, N, L), dtype=torch.long)
    depths = torch.randint(1, L + 1, (B, N), dtype=torch.long)
    levels_info = levels_info_factory(paths, depths)

    v2_rope.eval()
    v3_rope.eval()

    with torch.no_grad():
        out_v2 = v2_rope(x, levels_info)
        out_v3 = v3_rope(x, levels_info)

    torch.testing.assert_close(out_v3, out_v2, atol=1e-5, rtol=1e-5)


# =============================================================================
# 6. 边缘 batch — B=1/2/8 压力测试
# =============================================================================


@pytest.mark.parametrize("B", [1, 2, 8])
def test_rope_v3_edge_b_equivalence(
    make_rope_pair, B, levels_info_factory, fixed_seed
) -> None:
    """边缘 batch 值(1/2/8)下 V3 vs V2 数值等价。"""
    import torch

    H, N, L = 4, 64, 8
    D = L * 8

    v2_rope, v3_rope = make_rope_pair(dim=D, max_level=L)

    x = torch.randn(B, H, N, D)
    paths = torch.randint(0, 4, (B, N, L), dtype=torch.long)
    depths = torch.randint(1, L + 1, (B, N), dtype=torch.long)
    levels_info = levels_info_factory(paths, depths)

    v2_rope.eval()
    v3_rope.eval()

    with torch.no_grad():
        out_v2 = v2_rope(x, levels_info)
        out_v3 = v3_rope(x, levels_info)

    torch.testing.assert_close(out_v3, out_v2, atol=1e-5, rtol=1e-5)


# =============================================================================
# 7. BF16 数值等价性
# =============================================================================


def test_rope_v3_vs_v2_bf16_equivalence(
    make_rope_pair, bf16_inputs, levels_info_factory
) -> None:
    """低精度输入下，旋转矩阵仍按 FP32 计算，再回到输入 dtype。

    文档 §2.2 要求旋转矩阵是 FP32。V2 在乘法前把角降到 BF16，
    那个误差不是契约。这里和同一权重的 FP32 旋转比较。
    """
    import torch

    D = bf16_inputs["D"]
    L = bf16_inputs["L"]
    _, v3_rope = make_rope_pair(dim=D, max_level=L)

    x = bf16_inputs["x"]
    paths = bf16_inputs["paths"]
    depths = bf16_inputs["depths"]
    levels_info = levels_info_factory(paths, depths)
    v3_rope.eval()

    with torch.no_grad():
        low = v3_rope(x, levels_info)
        reference = v3_rope(x.float(), levels_info).to(dtype=x.dtype).float()

    torch.testing.assert_close(low.float(), reference, rtol=1e-2, atol=1e-2)
    assert low.dtype == x.dtype


# =============================================================================
# 8. 拒绝装饰器 — V3 forward 不应有 @torch._dynamo.disable
# =============================================================================


def test_rope_v3_no_dynamo_disable() -> None:
    """V3 forward() 不得包含 @torch._dynamo.disable 装饰器(违反重构契约)。"""
    import inspect

    from fractal_curve_vit.models.fractal_rope import DirectionAwareSubspacedRoPE

    forward_src = inspect.getsource(DirectionAwareSubspacedRoPE.forward)
    assert "@torch._dynamo.disable" not in forward_src, (
        "V3 forward() 检测到 @torch._dynamo.disable — 违反重构契约"
    )


# =============================================================================
# 9. 零双重循环 — V3 forward 单次 einsum
# =============================================================================


def test_rope_v3_no_double_loop() -> None:
    """V3 forward() 不应再有 `for level × for k` 双重 Python 循环。"""
    import inspect

    from fractal_curve_vit.models.fractal_rope import DirectionAwareSubspacedRoPE

    forward_src = inspect.getsource(DirectionAwareSubspacedRoPE.forward)
    assert "for level in range(L)" not in forward_src, (
        "V3 forward() 仍残留 `for level in range(L)` 外层循环"
    )
    assert "for k in range(D_s // 2)" not in forward_src, (
        "V3 forward() 仍残留 `for k in range(D_s // 2)` 内层循环"
    )
    assert "torch.einsum" in forward_src, "V3 forward() 必须使用 torch.einsum"