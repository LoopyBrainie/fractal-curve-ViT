"""几何重映射必须保持相邻象限的角度差。

文档 §1.4.3 的基础角是格雷码顺序::

    象限 0, 1, 2, 3 → 0, π/2, 3π/2, π

相邻象限的角度差必须是 π/2。每个方向行都是 {0, 1, 2, 3} 的置换，
不能把两个象限映到同一个标准象限。
"""

from __future__ import annotations

import math

import torch

from fractal_curve_vit.core.constants import GEOM_MAP_TABLE


def test_every_direction_keeps_quarter_turn_neighbors() -> None:
    angles = torch.tensor([0.0, 0.5, 1.5, 1.0]) * math.pi
    assert GEOM_MAP_TABLE.shape == (4, 4)
    for direction in range(4):
        row = GEOM_MAP_TABLE[direction]
        assert sorted(row.tolist()) == [0, 1, 2, 3]
        mapped = angles[row]
        for left, right in ((0, 1), (1, 3), (3, 2), (2, 0)):
            delta = torch.atan2(
                torch.sin(mapped[left] - mapped[right]),
                torch.cos(mapped[left] - mapped[right]),
            ).abs()
            torch.testing.assert_close(delta, torch.tensor(math.pi / 2), atol=1e-6, rtol=0)
