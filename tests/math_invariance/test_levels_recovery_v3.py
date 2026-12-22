"""torch.compile 可能展开的 levels_info 维度必须恢复成 ``[B, N, L+1]``。

文档 §5.10::

    2 维且最后一维能被 L+1 整除:
        [B, N*(L+1)] -> [B, N, L+1]
    4 维且中间两维都是 1:
        [B, 1, 1, L+1] -> [B, 1, L+1]

不能整除或其它 4 维形状必须拒绝，不能静默展平。
恢复后的深度仍在末列。
"""

from __future__ import annotations

import pytest
import torch

from fractal_curve_vit.core.levels_info import LevelsInfo


def test_flat_rows_recover_when_width_divides_level_count() -> None:
    flat = torch.tensor([[0, 1, 2], [3, 0, 4]])
    levels = LevelsInfo(flat, max_level=2)
    assert levels.data.shape == (2, 1, 3)
    assert torch.equal(levels.paths, torch.tensor([[[0, 1]], [[3, 0]]]))
    assert torch.equal(levels.depths, torch.tensor([[2], [4]]))


def test_multiple_tokens_recover_from_concatenated_rows() -> None:
    tokens = torch.arange(12).reshape(2, 2, 3)
    levels = LevelsInfo(tokens.reshape(2, 6), max_level=2)
    assert levels.data.shape == (2, 2, 3)
    assert torch.equal(levels.data, tokens)


def test_unit_middle_dimensions_collapse_to_three() -> None:
    expanded = torch.tensor([[[[1, 2, 3]]]])
    levels = LevelsInfo(expanded, max_level=2)
    assert levels.data.shape == (1, 1, 3)
    assert torch.equal(levels.depths, torch.tensor([[3]]))


def test_non_divisible_flat_rows_are_rejected() -> None:
    with pytest.raises(ValueError, match="无法恢复"):
        LevelsInfo(torch.zeros(2, 5), max_level=2)


def test_other_four_dimensional_shapes_are_rejected() -> None:
    with pytest.raises(ValueError, match="无法恢复"):
        LevelsInfo(torch.zeros(1, 2, 1, 3), max_level=2)


def test_three_dimensional_input_is_unchanged() -> None:
    data = torch.tensor([[[0, 1, 2]]])
    levels = LevelsInfo(data, max_level=2)
    assert levels.data is data
