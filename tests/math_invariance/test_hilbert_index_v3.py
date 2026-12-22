"""Hilbert 索引 — 按指导文档的公式，不按源仓库的 LUT。

文档写了两句必须同时成立的话::

    H_raw = Σ q_k · 4^{d-k}
    H_norm = (H_raw / 4^d)^{1/d} ∈ [0, 1)

若求和含 d+1 个象限，H_raw / 4^d 可以大于 1，第二句失败。
因此深度 d 只编码前 d 个象限::

    H_raw(d) = Σ_{k=0}^{d-1} q_k · 4^{d-1-k}
    H_child = 4 · H_parent + q

这是四叉树的 base-4 前缀整数，不是 Butz 曲线距离。
源仓库在这个整数之后又查了一张 Hilbert 置换表，文档公式里没有那一步。
"""

from __future__ import annotations

import math

import torch

from fractal_curve_vit.core.curve_hilbert import HilbertCurve
from fractal_curve_vit.core.levels_info import LevelsInfo, hilbert_index, normalize_hilbert_index
from fractal_curve_vit.models.fractal_path import quadrant_paths


def _raw(path: list[int]) -> int:
    value = 0
    for quadrant in path:
        value = 4 * value + quadrant
    return value


class TestPrefixInteger:
    def test_depth_one_is_the_quadrant(self) -> None:
        paths = torch.tensor([[[3, 0, 0]]])
        depths = torch.tensor([[1]])
        assert torch.equal(hilbert_index(paths, depths), torch.tensor([[3]]))

    def test_child_is_four_times_parent_plus_quadrant(self) -> None:
        parent = [1, 0]
        child = [1, 0, 2]
        paths = torch.tensor([[parent + [0], child]])
        depths = torch.tensor([[2, 3]])
        got = hilbert_index(paths, depths)
        assert int(got[0, 0]) == _raw(parent)
        assert int(got[0, 1]) == 4 * _raw(parent) + 2

    def test_padding_depth_is_zero(self) -> None:
        paths = torch.tensor([[[1, 2, 3], [0, 0, 1]]])
        depths = torch.tensor([[0, -1]])
        assert torch.equal(hilbert_index(paths, depths), torch.zeros(1, 2, dtype=torch.long))

    def test_is_not_butz_curve_distance(self) -> None:
        # (x, y) = (1, 0) 的最粗象限是 1。Butz 距离是 3。公式要的是 1。
        paths = quadrant_paths(torch.tensor([[1]]), torch.tensor([[0]]), 1)
        got = hilbert_index(paths, torch.tensor([[1]]))
        curve = HilbertCurve.xy_to_d(2, 1, 0)
        assert int(got) == 1
        assert curve == 3
        assert int(got) != curve


class TestNormalization:
    def test_unit_interval_and_closed_form(self) -> None:
        paths = torch.tensor([[[1, 2, 0, 0]]])
        depths = torch.tensor([[2]])
        got = normalize_hilbert_index(hilbert_index(paths, depths), depths)
        expected = math.sqrt(6 / 16)
        torch.testing.assert_close(got, torch.tensor([[expected]]), atol=1e-6, rtol=1e-6)
        assert 0.0 <= float(got) < 1.0

    def test_random_prefixes_stay_below_one(self) -> None:
        torch.manual_seed(0)
        paths = torch.randint(0, 4, (4, 7, 8))
        depths = torch.randint(1, 9, (4, 7))
        got = hilbert_index(paths, depths, normalize=True)
        assert torch.isfinite(got).all()
        assert float(got.min()) >= 0.0
        assert float(got.max()) < 1.0

    def test_depth_above_twelve_does_not_overflow(self) -> None:
        distance = torch.tensor([4**12 - 1], dtype=torch.long)
        depth = torch.tensor([40])
        got = normalize_hilbert_index(distance, depth)
        assert torch.isfinite(got).all()
        capped = (float(distance) / float(4**12)) ** (1.0 / 12.0)
        torch.testing.assert_close(got, torch.tensor([capped]), atol=1e-5, rtol=1e-5)


class TestLevelsInfoAdapter:
    def test_method_uses_bridge_layout(self) -> None:
        # 末列是深度，前面是路径。列 0 的 -1 是 CLS sentinel，不能被当成深度。
        data = torch.tensor([[[-1, 1, 2, 0], [0, 2, 0, 2]]])
        info = LevelsInfo(data=data, max_level=3)
        got = info.get_hilbert_indices()
        # 第一条 depth=0 → 0；第二条路径 [0, 2, 0]，深度 2 → 0*4+2 = 2
        assert torch.equal(got, torch.tensor([[0, 2]]))
        assert torch.equal(info.depths, data[..., 3])


class TestGpuContract:
    def test_no_host_sync(self) -> None:
        source = open(
            "/home/brra1n0/myProject/fractal-curve-ViT/src/fractal_curve_vit/core/levels_info.py"
        ).read()
        assert ".item()" not in source
        assert "torch._dynamo.disable" not in source
