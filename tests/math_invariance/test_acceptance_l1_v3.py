"""L1 基础层逐模块验收测试。

覆盖：
1. R12AuxLoss / balanced_prior：支持 device 参数避免 CPU->GPU 拷贝，且零图断裂。
2. SafeSoftplus：FP32 / BF16 / FP16 及极端值 (+inf / -1e4) 前反向均有限且不超上界，零图断裂。
3. HilbertCurve：全网格双射、相邻步长 L1=1 <= sqrt(2) 局部性、零图断裂。
4. LevelsInfo / hilbert_index / normalize_hilbert_index：零图断裂。
5. constants：NEXT_DIR_TABLE Klein-4 群代数性质（置换 + d^1^q）与类型注解一致性。
"""

from __future__ import annotations

import inspect
import math

import pytest
import torch

from fractal_curve_vit.core.constants import (
    NEXT_DIR_TABLE,
    SCALE_CLAMP_BOUND,
    compute_k_bounds,
)
from fractal_curve_vit.core.curve_hilbert import HilbertCurve
from fractal_curve_vit.core.levels_info import hilbert_index, normalize_hilbert_index
from fractal_curve_vit.core.measure_auxiliary_loss import R12AuxLoss, balanced_prior
from fractal_curve_vit.core.numerical_stability import SafeSoftplus


def _explain(fn, *args) -> tuple[int, int]:
    torch._dynamo.reset()
    exp = torch._dynamo.explain(fn)(*args)
    return exp.graph_break_count, exp.graph_count


def test_balanced_prior_accepts_device_keyword() -> None:
    sig = inspect.signature(balanced_prior)
    assert "device" in sig.parameters
    q = balanced_prior(3, prior_type="geometric", device=torch.device("cpu"))
    raw = torch.tensor([4.0 ** (-d) for d in range(4)], dtype=torch.float32)
    torch.testing.assert_close(q, raw / raw.sum(), atol=1e-6, rtol=1e-6)
    assert q.device == torch.device("cpu")


def test_r12_aux_loss_has_no_graph_break() -> None:
    loss_mod = R12AuxLoss()
    parent = torch.randn(8)
    child = torch.randn(8)
    dist = torch.tensor([0.5, 0.3, 0.2])
    breaks, graphs = _explain(loss_mod, parent, child, dist)
    assert breaks == 0
    assert graphs >= 1


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_safe_softplus_extreme_values_and_dtypes(dtype: torch.dtype) -> None:
    layer = SafeSoftplus()
    values = torch.tensor([-1000.0, 0.0, 1.3133, 15.0, 40.0, 100.0, float("inf")], dtype=dtype)
    leaf = values.clone().requires_grad_(True)
    out = layer(leaf)
    assert out.dtype == dtype
    assert torch.isfinite(out).all()
    assert (out <= SCALE_CLAMP_BOUND).all()
    assert (out >= 0).all()
    # 单调非降
    assert (out[1:] >= out[:-1]).all()
    out.sum().backward()
    assert leaf.grad is not None
    assert torch.isfinite(leaf.grad).all()


def test_safe_softplus_has_no_graph_break() -> None:
    layer = SafeSoftplus()
    x = torch.randn(16)
    breaks, graphs = _explain(layer, x)
    assert breaks == 0
    assert graphs >= 1


def test_safe_softplus_avoids_where_unselected_inf_grad() -> None:
    source = inspect.getsource(SafeSoftplus.forward)
    assert "clamp(max=" in source
    assert "torch.where" not in source


def test_hilbert_curve_bijection_locality_and_no_graph_break() -> None:
    n = 8
    d = torch.arange(n * n, dtype=torch.long)
    x, y = HilbertCurve.d_to_xy_batch(n, d)
    recovered = HilbertCurve.xy_to_d_batch(n, x, y)
    assert torch.equal(recovered, d)
    # 连续点 L1 距离 == 1 <= sqrt(2)
    step_l1 = (x[1:] - x[:-1]).abs() + (y[1:] - y[:-1]).abs()
    assert torch.all(step_l1 == 1)
    assert (step_l1.float() <= math.sqrt(2)).all()

    breaks, graphs = _explain(lambda gx, gy: HilbertCurve.xy_to_d_batch(n, gx, gy), x, y)
    assert breaks == 0
    assert graphs >= 1


def test_hilbert_index_and_normalize_have_no_graph_break() -> None:
    paths = torch.randint(0, 4, (2, 6, 4), dtype=torch.long)
    depths = torch.tensor([[0, 1, 2, 3, 4, -1], [1, 2, 3, 4, 0, -1]], dtype=torch.long)
    breaks, graphs = _explain(lambda p, d: hilbert_index(p, d, normalize=True), paths, depths)
    assert breaks == 0
    assert graphs >= 1
    raw = hilbert_index(paths, depths, normalize=False)
    breaks_n, graphs_n = _explain(normalize_hilbert_index, raw, depths)
    assert breaks_n == 0
    assert graphs_n >= 1


def test_next_dir_table_klein4_group_and_comment_consistency() -> None:
    assert NEXT_DIR_TABLE.shape == (4, 4)
    for d in range(4):
        assert sorted(NEXT_DIR_TABLE[d].tolist()) == [0, 1, 2, 3]
        assert sorted(NEXT_DIR_TABLE[:, d].tolist()) == [0, 1, 2, 3]
        for q in range(4):
            assert int(NEXT_DIR_TABLE[d, q]) == (d ^ 1) ^ q
    # 核对行注释与代码值 [0, 1, 2, 3] 一致（不再误写 q0->Down, q2->Up）
    import fractal_curve_vit.core.constants as constants_mod

    src = inspect.getsource(constants_mod)
    assert "Parent Right (1): q0→Down" not in src


def test_compute_k_bounds_image_size_annotation() -> None:
    import typing

    hints = typing.get_type_hints(compute_k_bounds)
    ann = str(hints["image_size"])
    assert "tuple" in ann.lower() or "Tuple" in ann
