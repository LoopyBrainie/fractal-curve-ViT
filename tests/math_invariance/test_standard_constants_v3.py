"""文档 §1.8.4 的 v1.3 常量。

这些值只有名称和数值，没有计算规则。测试只锁文档写出的数，
不从源码补 ``POLAR_VORONOI_WBA64_THRESHOLD = 2.5`` 这类未列入的门槛。
"""

from __future__ import annotations

from fractal_curve_vit.core import constants


def test_polar_voronoi_schedule_matches_documented_table() -> None:
    assert constants.POLAR_VORONOI_SIGMA_FINAL == 0.7
    assert constants.POLAR_VORONOI_EPOCH_SOFT_START == 5
    assert constants.POLAR_VORONOI_EPOCH_FULL == 16
    assert constants.POLAR_VORONOI_WBA64_BOUNDARY == 2.55


def test_block_and_loss_coefficients_match_documented_table() -> None:
    assert constants.EAHBP_BLOCK_SIZE == 16
    assert constants.R12_LAMBDA_TREE == 0.10
    assert constants.R12_LAMBDA_SKEW == 0.10
