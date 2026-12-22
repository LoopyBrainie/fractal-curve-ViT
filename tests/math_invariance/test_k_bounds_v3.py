"""K 覆盖率边界的闭式。

文档 §1.8.3::

    N = Σ_{d=0}^{L} 4^d = (4^{L+1} - 1) / 3
    scale = sqrt(min(H, W) / 224)
    K_min = max(K_MIN_HARD, ceil(N × coverage_min))
    K_max = min(K_MAX_HARD, ceil(N × coverage_max × scale))

参照实现只用整数算术，不调用模块函数。``image_size`` 可以是边长，
也可以是 ``(H, W)``；矩形时取短边。K_min 不随分辨率变化。
"""

from __future__ import annotations

import math

import pytest

from fractal_curve_vit.core.constants import (
    K_ADAPTIVE_REFERENCE_SIZE,
    K_MAX_HARD_LIMIT,
    K_MIN_HARD_LIMIT,
    compute_k_bounds,
    quadtree_node_count,
)


def _reference(max_level: int, coverage_min: float, coverage_max: float, image_size):
    nodes = (4 ** (max_level + 1) - 1) // 3
    if isinstance(image_size, tuple):
        side = min(image_size)
    else:
        side = image_size
    scale = math.sqrt(side / K_ADAPTIVE_REFERENCE_SIZE)
    k_min = max(K_MIN_HARD_LIMIT, math.ceil(nodes * coverage_min))
    k_max = min(K_MAX_HARD_LIMIT, math.ceil(nodes * coverage_max * scale))
    return k_min, k_max


def test_node_count_is_closed_geometric_sum() -> None:
    assert quadtree_node_count(0) == 1
    assert quadtree_node_count(1) == 5
    assert quadtree_node_count(4) == 1 + 4 + 16 + 64 + 256
    assert quadtree_node_count(8) == (4 ** 9 - 1) // 3


@pytest.mark.parametrize(
    ("level", "coverage_min", "coverage_max", "image_size"),
    [
        (4, 0.01, 0.25, 224),
        (4, 0.01, 0.25, 56),
        (4, 0.01, 0.25, 896),
        (6, 0.05, 0.5, (112, 448)),
        (2, 0.01, 0.01, 224),
    ],
)
def test_bounds_match_documented_formula(level, coverage_min, coverage_max, image_size) -> None:
    assert compute_k_bounds(level, coverage_min, coverage_max, image_size) == _reference(
        level, coverage_min, coverage_max, image_size
    )


def test_short_side_sets_scale_and_min_is_resolution_free() -> None:
    wide = compute_k_bounds(6, 0.01, 0.5, (112, 896))
    tall = compute_k_bounds(6, 0.01, 0.5, (896, 112))
    square = compute_k_bounds(6, 0.01, 0.5, 112)
    assert wide == tall == square

    small = compute_k_bounds(4, 0.01, 0.25, 56)
    reference = compute_k_bounds(4, 0.01, 0.25, 224)
    assert small[0] == reference[0]
    assert small[1] < reference[1]


def test_hard_limits_are_the_documented_constants() -> None:
    tiny = compute_k_bounds(0, 0.01, 0.01, 224)
    assert tiny[0] == K_MIN_HARD_LIMIT

    huge = compute_k_bounds(12, 0.01, 1.0, 4096)
    assert huge[1] == K_MAX_HARD_LIMIT
