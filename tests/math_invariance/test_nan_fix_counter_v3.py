"""数值稳定性计数器接口（文档 §5.1.4 / §5.2）。

    COUNT_DICT = {"safe_softplus": 0, "nan_grad_hooks": 0}
    increment_nan_fix("safe_softplus")

这是训练器侧的诊断记账（Python dict），不在模型 forward 热路径，
与 NaNGuard 同类。键与递增语义来自文档；不臆造源码的 DDP 广播细节。
"""

from __future__ import annotations

from fractal_curve_vit.core.numerical_stability import (
    get_nan_fix_count,
    increment_nan_fix,
    reset_nan_fix_count,
)


def test_documented_keys_start_at_zero() -> None:
    reset_nan_fix_count()
    counts = get_nan_fix_count()
    assert counts["safe_softplus"] == 0
    assert counts["nan_grad_hooks"] == 0


def test_increment_targets_named_scope() -> None:
    reset_nan_fix_count()
    increment_nan_fix("safe_softplus")
    increment_nan_fix("safe_softplus")
    increment_nan_fix("nan_grad_hooks", count=3)
    counts = get_nan_fix_count()
    assert counts["safe_softplus"] == 2
    assert counts["nan_grad_hooks"] == 3


def test_getter_returns_a_copy() -> None:
    reset_nan_fix_count()
    snapshot = get_nan_fix_count()
    snapshot["safe_softplus"] = 999
    assert get_nan_fix_count()["safe_softplus"] == 0


def test_unknown_scope_is_created() -> None:
    reset_nan_fix_count()
    increment_nan_fix("custom_scope", count=2)
    assert get_nan_fix_count()["custom_scope"] == 2
    reset_nan_fix_count()
    assert "custom_scope" not in get_nan_fix_count()
