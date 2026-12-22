"""V3 四叉树路径编码器 — 数学不变性。

闭式契约（不依赖源仓库运行时）
--------------------------------
1. 象限位运算：
       q_l = bit(x, L-1-l) + 2 * bit(y, L-1-l)
   编码 0=左上, 1=右上, 2=左下, 3=右下。
2. 区域中心 → 网格：
       g = (c * 2^L) // img_size, 再套用同一位运算。
3. 旋转状态：
       r[l] = ∏_{k=0}^{l} 1[q_k ∈ {0, 3}]
4. 旋转方向（源实现饱和语义，不是环绕）：
       d[l] = min(3, Σ_{k=0}^{l} 1[q_k ∈ {0, 3}])
5. LCA 深度：
       LCA(i, j) = Σ_d ∏_{k≤d} 1[p_i[k] = p_j[k]]
6. GPU 契约：热路径无 ``@torch._dynamo.disable``、无 ``.item()``。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fractal_curve_vit.models.fractal_path import (  # noqa: E402
    OrientationExtractor,
    VectorizedPathEncoder,
    common_ancestor_depth,
    quadrant_paths,
    quadrant_paths_from_regions,
    rotation_directions,
    rotation_states,
)


def _reference_quadrant_paths(x: torch.Tensor, y: torch.Tensor, max_level: int) -> torch.Tensor:
    """独立标量 oracle：q_l = bit(x, L-1-l) + 2*bit(y, L-1-l)。"""
    rows = []
    for xi, yi in zip(x.tolist(), y.tolist(), strict=True):
        path = []
        for level in range(max_level):
            shift = max_level - 1 - level
            path.append(((xi >> shift) & 1) + 2 * ((yi >> shift) & 1))
        rows.append(path)
    return torch.tensor(rows, dtype=torch.long, device=x.device)


class TestQuadrantPaths:
    def test_matches_closed_form_on_full_grid(self) -> None:
        level = 3
        n = 1 << level
        ys, xs = torch.meshgrid(
            torch.arange(n), torch.arange(n), indexing="ij"
        )
        got = quadrant_paths(xs.reshape(-1), ys.reshape(-1), level)
        expected = _reference_quadrant_paths(xs.reshape(-1), ys.reshape(-1), level)
        assert torch.equal(got, expected)
        assert got.shape == (n * n, level)
        assert int(got.min()) >= 0 and int(got.max()) <= 3

    def test_known_corners(self) -> None:
        # (0,0) 全程左上；(1,0) 最粗层右上；(0,1) 最粗层左下；(1,1) 最粗层右下。
        x = torch.tensor([0, 1, 0, 1])
        y = torch.tensor([0, 0, 1, 1])
        got = quadrant_paths(x, y, 1)
        assert torch.equal(got, torch.tensor([[0], [1], [2], [3]]))

    def test_max_level_zero_is_empty_path(self) -> None:
        got = quadrant_paths(torch.tensor([0, 3]), torch.tensor([1, 2]), 0)
        assert got.shape == (2, 0)
        assert got.dtype == torch.long

    def test_batch_leading_dims_broadcast(self) -> None:
        x = torch.randint(0, 16, (2, 5))
        y = torch.randint(0, 16, (2, 5))
        got = quadrant_paths(x, y, 4)
        flat = quadrant_paths(x.reshape(-1), y.reshape(-1), 4)
        assert torch.equal(got, flat.view(2, 5, 4))

    def test_accepts_bool_and_int_inputs(self) -> None:
        x = torch.tensor([True, False, True])
        y = torch.tensor([False, True, True])
        got = quadrant_paths(x, y, 1)
        assert torch.equal(got, torch.tensor([[1], [2], [3]]))


class TestPathsFromRegions:
    def test_center_quantization_matches_grid_paths(self) -> None:
        # 8x8 图像，max_level=3 → grid_size=8，中心整除后等于网格坐标。
        regions = torch.tensor(
            [
                [0, 0, 1, 1],    # center (0, 0)
                [2, 0, 3, 1],    # center (2, 0)
                [0, 4, 1, 5],    # center (2, 4) wait: (0+1)//2=0, (4+5)//2=4
                [6, 6, 7, 7],    # center (6, 6)
            ],
            dtype=torch.long,
        )
        # Fix the third box so the comment matches the arithmetic used by the contract.
        regions[2] = torch.tensor([0, 4, 1, 5])
        got = quadrant_paths_from_regions(regions, image_size=8, max_level=3)
        centers_x = (regions[:, 0] + regions[:, 2]) // 2
        centers_y = (regions[:, 1] + regions[:, 3]) // 2
        expected = quadrant_paths(centers_x, centers_y, 3)
        assert torch.equal(got, expected)

    def test_rectangular_image_uses_max_side(self) -> None:
        regions = torch.tensor([[0, 0, 3, 3]], dtype=torch.long)
        square = quadrant_paths_from_regions(regions, image_size=8, max_level=2)
        rect = quadrant_paths_from_regions(regions, image_size=(8, 4), max_level=2)
        assert torch.equal(rect, square)

    def test_2d_and_3d_regions(self) -> None:
        regions = torch.randint(0, 16, (2, 4, 4))
        # Make boxes well-ordered so centers are defined the same way.
        x1 = regions[..., 0]
        x2 = regions[..., 2]
        y1 = regions[..., 1]
        y2 = regions[..., 3]
        regions = torch.stack([torch.minimum(x1, x2), torch.minimum(y1, y2),
                               torch.maximum(x1, x2), torch.maximum(y1, y2)], dim=-1)
        batched = quadrant_paths_from_regions(regions, image_size=32, max_level=4)
        flat = quadrant_paths_from_regions(regions.reshape(-1, 4), image_size=32, max_level=4)
        assert batched.shape == (2, 4, 4)
        assert torch.equal(batched.reshape(-1, 4), flat)

    def test_clamps_centers_outside_grid(self) -> None:
        regions = torch.tensor([[100, 100, 120, 120]], dtype=torch.long)
        got = quadrant_paths_from_regions(regions, image_size=8, max_level=2)
        corner = quadrant_paths(torch.tensor([3]), torch.tensor([3]), 2)
        assert torch.equal(got, corner)

    def test_image_size_zero_does_not_divide_by_zero(self) -> None:
        regions = torch.tensor([[0, 0, 1, 1]], dtype=torch.long)
        got = quadrant_paths_from_regions(regions, image_size=0, max_level=2)
        origin = quadrant_paths(torch.tensor([0]), torch.tensor([0]), 2)
        assert torch.equal(got, origin)


class TestRotation:
    def test_states_are_prefix_products(self) -> None:
        paths = torch.tensor(
            [
                [[0, 0, 1, 3]],  # flips at 0,0,no,3 → 1,1,0,0
                [[1, 2, 0, 3]],  # 前两层非翻转把前缀积钉在 0
                [[3, 1, 1, 0]],  # flip, then two non-flips kill the product
            ]
        )
        got = rotation_states(paths)
        expected = torch.tensor(
            [
                [[1, 1, 0, 0]],
                [[0, 0, 0, 0]],
                [[1, 0, 0, 0]],
            ]
        )
        assert torch.equal(got, expected)

    def test_directions_saturate_at_three(self) -> None:
        paths = torch.tensor([[[0, 3, 0, 3, 0, 1]]])  # five flips then a non-flip
        got = rotation_directions(paths)
        # 源实现 clamp(0, 3)，第五次翻转不环绕回 0。
        assert torch.equal(got, torch.tensor([[[1, 2, 3, 3, 3, 3]]]))

    def test_states_and_directions_share_device(self) -> None:
        paths = torch.randint(0, 4, (2, 3, 5))
        assert rotation_states(paths).device == paths.device
        assert rotation_directions(paths).device == paths.device


class TestCommonAncestor:
    def test_prefix_length_matrix(self) -> None:
        paths = torch.tensor(
            [
                [0, 1, 2, 3],
                [0, 1, 2, 0],
                [0, 1, 3, 3],
                [1, 1, 2, 3],
            ]
        )
        got = common_ancestor_depth(paths)
        # diagonal is full depth; (0,1) shares 3; (0,2) shares 2; (0,3) shares 0.
        assert torch.equal(
            got,
            torch.tensor(
                [
                    [4, 3, 2, 0],
                    [3, 4, 2, 0],
                    [2, 2, 4, 0],
                    [0, 0, 0, 4],
                ]
            ),
        )

    def test_batched_matches_per_item(self) -> None:
        paths = torch.randint(0, 4, (3, 9, 5))
        got = common_ancestor_depth(paths, chunk_size=4)
        rows = [common_ancestor_depth(paths[i]) for i in range(3)]
        assert torch.equal(got, torch.stack(rows))

    def test_chunk_size_does_not_change_result(self) -> None:
        paths = torch.randint(0, 4, (2, 7, 6))
        full = common_ancestor_depth(paths, chunk_size=7)
        chunked = common_ancestor_depth(paths, chunk_size=3)
        assert torch.equal(full, chunked)


class TestOrientationExtractor:
    def test_depth_mask_drops_tail(self) -> None:
        torch.manual_seed(0)
        extractor = OrientationExtractor(max_level=4, embedding_dim=8)
        paths = torch.zeros(1, 1, 4, dtype=torch.long)  # every level flips
        # directions = [1, 2, 3, 0]; depth=2 keeps [1, 2] → sum 3
        with torch.no_grad():
            masked = extractor(paths, depths=torch.tensor([[2]]))
            raw = extractor.direction_embedding(torch.tensor([[3]]))
        assert torch.allclose(masked, raw)

    def test_unmasked_mean_is_differentiable(self) -> None:
        extractor = OrientationExtractor(max_level=3, embedding_dim=4)
        paths = torch.tensor([[[0, 3, 1]]])
        out = extractor(paths)
        out.sum().backward()
        assert extractor.direction_embedding.weight.grad is not None


class TestEncoderFacade:
    def test_encoder_delegates_without_config_object(self) -> None:
        x = torch.tensor([0, 1, 2, 3])
        y = torch.tensor([0, 0, 1, 1])
        via_fn = quadrant_paths(x, y, 2)
        via_cls = VectorizedPathEncoder.compute_quadrant_paths(x, y, 2)
        assert torch.equal(via_fn, via_cls)


class TestGpuContract:
    def test_hot_path_has_no_dynamo_disable_or_item(self) -> None:
        source = Path(
            "/home/brra1n0/myProject/fractal-curve-ViT/src/fractal_curve_vit/models/fractal_path.py"
        ).read_text()
        code = "\n".join(
            line for line in source.splitlines() if not line.lstrip().startswith(("\"\"\"", "#"))
        )
        assert "torch._dynamo.disable" not in code
        assert ".item()" not in code
        assert "for d in range" not in code

    def test_quadrant_paths_are_data_parallel(self) -> None:
        """同一函数在批量与逐点调用上逐元素一致，不依赖编译后端。"""
        x = torch.arange(16)
        y = (torch.arange(16) * 3) % 8
        batched = quadrant_paths(x, y, 3)
        singles = torch.stack([
            quadrant_paths(x[i : i + 1], y[i : i + 1], 3).squeeze(0)
            for i in range(x.shape[0])
        ])
        assert torch.equal(batched, singles)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
