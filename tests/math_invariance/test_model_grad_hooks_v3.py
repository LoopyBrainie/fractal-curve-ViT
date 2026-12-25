"""主模型在所有可训练参数上做无分支 NaN/Inf 梯度钳制。

文档 §5.1.1 的 `_register_all_nan_grad_hooks` 覆盖 cls_token 与全部参数，
§6.4 不变量 #8 要求映射 ``nan=0, posinf=1, neginf=-1``。
MODULE_REFACTOR_DECISIONS §2.6 要求去掉 ``if not isfinite().all()`` 分支，
改成无条件 ``torch.nan_to_num``。

钩子作用于反向传播的梯度，不改变前向数值。重复注册不叠加。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.contract import FractalViTConfig
from fractal_curve_vit.models.fractal_vit import FractalCurveViT


def _model(*, enable_nan_grad_hooks: bool = True) -> FractalCurveViT:
    torch.manual_seed(0)
    return FractalCurveViT(
        FractalViTConfig(
            dim=32,
            heads=1,
            dim_head=32,
            num_classes=2,
            depth=1,
            enable_nan_grad_hooks=enable_nan_grad_hooks,
        )
    )


def test_nonfinite_gradient_on_head_is_sanitized() -> None:
    model = _model()
    param = model.head.weight
    with torch.no_grad():
        param.zero_()
    # sqrt 在 0 处导数为 +inf；未注册钩子时 grad 会是 inf。
    model.head.weight.sqrt().sum().backward()
    assert torch.isfinite(param.grad).all()
    torch.testing.assert_close(param.grad, torch.ones_like(param.grad))


def test_negative_infinity_maps_to_minus_one() -> None:
    model = _model()
    param = model.head.weight
    with torch.no_grad():
        param.zero_()
    # -sqrt 在 0 处导数为 -inf。
    (-model.head.weight.sqrt()).sum().backward()
    torch.testing.assert_close(param.grad, -torch.ones_like(param.grad))


def test_finite_gradient_is_unchanged() -> None:
    model = _model()
    param = model.head.weight
    (param * 2.0).sum().backward()
    torch.testing.assert_close(param.grad, 2.0 * torch.ones_like(param.grad))


def test_reregistration_does_not_stack_hooks() -> None:
    model = _model()
    first = len(model._nan_grad_hooks)
    model._register_nan_grad_hooks()
    assert len(model._nan_grad_hooks) == first
    param = model.head.weight
    with torch.no_grad():
        param.zero_()
    param.sqrt().sum().backward()
    # 若叠加，inf 会被多次处理但结果仍是 1；这里验证句柄数不增长。
    torch.testing.assert_close(param.grad, torch.ones_like(param.grad))


def test_hook_covers_every_trainable_parameter() -> None:
    model = _model()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(model._nan_grad_hooks) == len(trainable)


def test_nan_grad_hooks_disabled_by_default_preserves_inf() -> None:
    model = _model(enable_nan_grad_hooks=False)
    assert len(model._nan_grad_hooks) == 0
    param = model.head.weight
    with torch.no_grad():
        param.zero_()
    param.sqrt().sum().backward()
    assert torch.isinf(param.grad).all()
