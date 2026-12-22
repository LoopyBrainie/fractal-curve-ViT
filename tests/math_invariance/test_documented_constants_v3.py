"""文档 §7.1 已核对的质检常量。

    MAMBA_LITE_PARAMS_TARGET = 44_000_000

这是参数量质检目标，不是模型结构公式。常量表必须保留这个数值，
不能从源码另取一个近似值。
"""

from __future__ import annotations

from fractal_curve_vit.core.constants import MAMBA_LITE_PARAMS_TARGET


def test_mamba_lite_target_is_the_audited_count() -> None:
    assert MAMBA_LITE_PARAMS_TARGET == 44_000_000
