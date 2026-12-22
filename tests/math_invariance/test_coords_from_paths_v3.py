"""路径到坐标 — 必须是象限编码的逆，而不是源实现里对调后的位。

象限编码::

    q = bit(x) + 2 * bit(y)
    bit(x) = q & 1
    bit(y) = (q >> 1) & 1

因此深度为 L 的路径必须还原出原网格坐标。源 ``coords_from_paths`` 把
高位当成 x、低位当成 y，会把右上还原成左下。本测试拒绝那种对调。
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fractal_curve_vit.models.fractal_path import (  # noqa: E402
    coords_from_paths,
    quadrant_paths,
)


def test_full_depth_inverts_quadrant_encoding() -> None:
    level = 3
    n = 1 << level
    ys, xs = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    paths = quadrant_paths(xs, ys, level).unsqueeze(0)
    depths = torch.full((1, n, n), level)
    coords = coords_from_paths(paths, depths, level)
    recovered = (coords * n).round().to(dtype=torch.long)
    assert torch.equal(recovered[..., 0], xs.unsqueeze(0))
    assert torch.equal(recovered[..., 1], ys.unsqueeze(0))


def test_depth_mask_drops_finer_bits() -> None:
    # (x, y) = (1, 2) = (0b001, 0b010) at level 3.
    # depth 1 keeps only the coarsest bit: x bit0 of the MSB is 0, y MSB is 0.
    paths = quadrant_paths(torch.tensor([[1]]), torch.tensor([[2]]), 3)
    shallow = coords_from_paths(paths, torch.tensor([[1]]), 3)
    assert torch.equal((shallow * 8).round().to(dtype=torch.long), torch.zeros(1, 1, 2, dtype=torch.long))
    full = coords_from_paths(paths, torch.tensor([[3]]), 3)
    assert torch.equal((full * 8).round().to(dtype=torch.long), torch.tensor([[[1, 2]]]))


def test_rejects_swapped_bit_assignment() -> None:
    """右上象限 q=1 的最粗层必须增大 x，而不是增大 y。"""
    paths = torch.tensor([[[1, 0, 0]]])
    coords = coords_from_paths(paths, torch.tensor([[1]]), 3)
    recovered = (coords * 8).round().to(dtype=torch.long)
    assert torch.equal(recovered, torch.tensor([[[4, 0]]]))
