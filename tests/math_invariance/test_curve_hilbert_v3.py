"""方形 Hilbert 曲线 — 数学不变性。

独立 oracle 是经典 Butz 迭代，不 import 实现，也不 import 源仓库。
批量张量路径必须与该 oracle 逐点一致，并且满足：

- 双射：``{0 .. n^2-1}`` 每个距离恰好出现一次
- 往返：``d_to_xy(xy_to_d(x, y)) == (x, y)``
- 邻接：曲线上相继点的曼哈顿距离为 1
- n=2 的四格表：``(0,0)->0, (0,1)->1, (1,1)->2, (1,0)->3``（先向上，再向右）
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fractal_curve_vit.core.curve_hilbert import (  # noqa: E402
    HilbertCurve,
    hilbert_distance_to_xy,
    xy_to_hilbert_distance,
)


def _oracle_xy_to_d(n: int, x: int, y: int) -> int:
    d = 0
    for shift in range(1, n.bit_length()):
        s = n >> shift
        rx = 1 if (x & s) > 0 else 0
        ry = 1 if (y & s) > 0 else 0
        d += s * s * ((3 * rx) ^ ry)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
    return d


def _oracle_d_to_xy(n: int, d: int) -> tuple[int, int]:
    x = y = 0
    s = 1
    for _ in range((n // 2).bit_length()):
        rx = 1 & (d >> 1)
        ry = 1 & (d ^ rx)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        d >>= 2
        s <<= 1
    return x, y


def _grid(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    ys, xs = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
    return xs.reshape(-1), ys.reshape(-1)


class TestClosedForm:
    def test_n2_canonical_table(self) -> None:
        # 源仓库 docstring 写成了先向右的表，运行结果是先向上。这里钉运行时契约。
        distances = torch.arange(4)
        got_x, got_y = HilbertCurve.d_to_xy_batch(2, distances)
        assert torch.equal(got_x, torch.tensor([0, 0, 1, 1]))
        assert torch.equal(got_y, torch.tensor([0, 1, 1, 0]))
        back = HilbertCurve.xy_to_d_batch(2, got_x, got_y)
        assert torch.equal(back, distances)

    @pytest.mark.parametrize("n", [1, 2, 4, 8, 16])
    def test_batch_matches_butz_oracle(self, n: int) -> None:
        x, y = _grid(n)
        got = HilbertCurve.xy_to_d_batch(n, x, y)
        expected = torch.tensor(
            [_oracle_xy_to_d(n, int(xi), int(yi)) for xi, yi in zip(x, y, strict=True)],
            dtype=torch.long,
        )
        assert torch.equal(got, expected)
        back_x, back_y = HilbertCurve.d_to_xy_batch(n, got)
        assert torch.equal(back_x, x)
        assert torch.equal(back_y, y)

    @pytest.mark.parametrize("n", [2, 4, 8])
    def test_inverse_matches_oracle_for_every_distance(self, n: int) -> None:
        distances = torch.arange(n * n)
        got_x, got_y = HilbertCurve.d_to_xy_batch(n, distances)
        expected = [_oracle_d_to_xy(n, int(d)) for d in distances]
        assert torch.equal(got_x, torch.tensor([p[0] for p in expected]))
        assert torch.equal(got_y, torch.tensor([p[1] for p in expected]))

    def test_scalar_wrappers_match_batch(self) -> None:
        assert xy_to_hilbert_distance(4, 2, 3) == HilbertCurve.xy_to_d(4, 2, 3)
        assert HilbertCurve.xy_to_d(4, 2, 3) == _oracle_xy_to_d(4, 2, 3)
        assert hilbert_distance_to_xy(4, 7) == HilbertCurve.d_to_xy(4, 7)
        assert HilbertCurve.d_to_xy(4, 7) == _oracle_d_to_xy(4, 7)


class TestInvariants:
    @pytest.mark.parametrize("n", [2, 4, 8, 16])
    def test_bijective_and_adjacent(self, n: int) -> None:
        x, y = _grid(n)
        distances = HilbertCurve.xy_to_d_batch(n, x, y)
        assert torch.equal(torch.sort(distances).values, torch.arange(n * n))
        order = torch.argsort(distances)
        path_x = x[order]
        path_y = y[order]
        steps = (path_x[1:] - path_x[:-1]).abs() + (path_y[1:] - path_y[:-1]).abs()
        assert torch.equal(steps, torch.ones_like(steps))

    def test_inputs_are_not_mutated(self) -> None:
        x = torch.tensor([0, 1, 2, 3])
        y = torch.tensor([3, 2, 1, 0])
        d = torch.arange(4)
        x_before, y_before, d_before = x.clone(), y.clone(), d.clone()
        HilbertCurve.xy_to_d_batch(4, x, y)
        HilbertCurve.d_to_xy_batch(4, d)
        assert torch.equal(x, x_before)
        assert torch.equal(y, y_before)
        assert torch.equal(d, d_before)

    def test_grid_shape_matches_flat(self) -> None:
        n = 8
        ys, xs = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
        flat = HilbertCurve.xy_to_d_batch(n, xs.reshape(-1), ys.reshape(-1))
        grid = HilbertCurve.xy_to_d_batch(n, xs, ys)
        assert torch.equal(grid, flat.view(n, n))

    def test_rejects_non_power_of_two(self) -> None:
        x = torch.zeros(1, dtype=torch.long)
        with pytest.raises(ValueError):
            HilbertCurve.xy_to_d_batch(3, x, x)
        with pytest.raises(ValueError):
            HilbertCurve.d_to_xy_batch(6, x)
        with pytest.raises(ValueError):
            HilbertCurve.xy_to_d(0, 0, 0)


class TestGpuContract:
    def test_no_host_sync_or_dynamo_disable(self) -> None:
        source = Path(
            "/home/brra1n0/myProject/fractal-curve-ViT/src/fractal_curve_vit/core/curve_hilbert.py"
        ).read_text()
        code = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith(('"""', "#"))
        )
        assert "torch._dynamo.disable" not in code
        assert ".item()" not in code
        assert "lru_cache" not in code

    def test_output_stays_on_input_device(self) -> None:
        x = torch.tensor([0, 1])
        y = torch.tensor([1, 0])
        d = HilbertCurve.xy_to_d_batch(2, x, y)
        assert d.device == x.device
        assert d.dtype == torch.long
