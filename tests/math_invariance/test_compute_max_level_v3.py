"""compute_max_level：可计算的最大图像分形深度。

最终公式（用户溯源裁定，源 depth_utils 实现为准，doc floor 是陈旧错误）::

    L = min(max_level_limit, max(0, ceil(log2(min(H, W) / min_patch_size))))

命名规范：图像分形深度 = max_level。(224,224),4 → 6（ceil），不是 doc 的 5。
"""

from __future__ import annotations

import math

import pytest

from fractal_curve_vit.core.constants import compute_max_level


def test_documented_examples_with_final_ceil() -> None:
    assert compute_max_level((64, 64), 4) == 4
    assert compute_max_level((224, 224), 4) == 6  # ceil(log2(56))，非 floor 的 5
    assert compute_max_level((512, 512), 4, max_level_limit=8) == 7
    assert compute_max_level((512, 512), 4) == 6  # 默认上限 MAX_LEVEL_CAPACITY = 6
    assert compute_max_level((112, 896), 4) == compute_max_level((112, 112), 4)
    assert compute_max_level((112, 896), 4) == math.ceil(math.log2(112 / 4))


def test_hard_limit_clamps() -> None:
    assert compute_max_level((64, 64), 4, max_level_limit=3) == 3
    assert compute_max_level((512, 512), 4, max_level_limit=8) == 7  # 显式 limit=8 不触发


def test_small_image_returns_zero() -> None:
    assert compute_max_level((2, 2), 4) == 0


def test_invalid_min_patch_rejected() -> None:
    with pytest.raises(ValueError):
        compute_max_level((64, 64), 0)


def test_square_int_input_accepted() -> None:
    assert compute_max_level(64, 4) == 4
