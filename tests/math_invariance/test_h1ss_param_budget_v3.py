"""H1SS 参数量必须低于文档上限。

文档 §1.7.6 把公理 A6 写成小于 10K 参数。44_000_000 是另一条质检目标，
不能拿来放宽 splitter。计数只包括可训练参数，不含 buffer。
"""

from __future__ import annotations

from fractal_curve_vit.core.constants import HMFT_K_HARD_GLOBAL_POOL
from fractal_curve_vit.models.hilbert_splitter import HilbertOptimalSplitter

A6_PARAM_LIMIT = 10_000


def test_h1ss_stays_under_documented_parameter_budget() -> None:
    splitter = HilbertOptimalSplitter(k=HMFT_K_HARD_GLOBAL_POOL)
    count = sum(parameter.numel() for parameter in splitter.parameters())
    assert count < A6_PARAM_LIMIT
    assert count == 7
