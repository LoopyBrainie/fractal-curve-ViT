"""2D Axial 坐标 RoPE（替代 atan2 极角退化实现）。

核心契约
--------
1. ``dim % 4 == 0``，前半维编码 x、后半维编码 y，各自 ``dim // 4`` 对频率。
2. 频率基 ``ω_k = θ_base^{-4k/D}`` 且 ``ω_0 = 1``。
3. 保留径向距离与二维坐标：``L=4``（16×16=256 格）中心坐标编码冲突率为 0%。
4. ``depth <= 0``（CLS 与 padding）旋转严格为单位矩阵。
5. ``||R q|| == ||q||``（模长守恒），无 ``cos/sin → atan2`` 往返，无 host sync。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fractal_curve_vit.models.fractal_path import coords_from_paths, quadrant_paths
from fractal_curve_vit.models.fractal_rope import Cartesian2DRoPE, resolve_c4_max_level

_ROPE_SRC = Path(__file__).resolve().parents[2] / "src/fractal_curve_vit/models/fractal_rope.py"


def _freqs(dim: int, theta: float) -> torch.Tensor:
    index = torch.arange(dim // 4, dtype=torch.float32)
    return theta ** (-4.0 * index / dim)


class TestAxialDefinition:
    def test_frequency_basis_and_divisibility(self) -> None:
        rope = Cartesian2DRoPE(8, theta=1000.0)
        assert rope.freqs.shape == (2,)
        torch.testing.assert_close(rope.freqs, _freqs(8, 1000.0), atol=1e-6, rtol=1e-6)
        assert rope.freqs[0].item() == 1.0

        with pytest.raises(ValueError):
            Cartesian2DRoPE(6)
        with pytest.raises(ValueError):
            Cartesian2DRoPE(0)

    def test_zero_collision_on_l4_grid_centers(self) -> None:
        rope = Cartesian2DRoPE(8, theta=10000.0)
        gx, gy = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="xy")
        paths = quadrant_paths(gx.reshape(-1), gy.reshape(-1), max_level=4)
        depths = torch.full((256,), 4, dtype=torch.long)
        coords = coords_from_paths(paths, depths, max_level=4, center=True)
        cos_phi, sin_phi = rope(coords.unsqueeze(0), depths=depths.unsqueeze(0), grid_scale=16.0)
        # Signature using (cos_x0, sin_x0, cos_y0, sin_y0) uniquely identifies all 256 cells
        sig = torch.stack((cos_phi[0, :, 0], sin_phi[0, :, 0], cos_phi[0, :, 2], sin_phi[0, :, 2]), dim=-1)
        unique_cells = torch.unique(torch.round(sig, decimals=5), dim=0)
        assert unique_cells.shape[0] == 256

    def test_depth_zero_and_padding_are_identity(self) -> None:
        rope = Cartesian2DRoPE(8)
        coords = torch.tensor([[[0.5, 0.5], [0.25, 0.75]]])
        depths = torch.tensor([[0, -1]])
        cos_phi, sin_phi = rope(coords, depths=depths, grid_scale=8.0)
        torch.testing.assert_close(cos_phi, torch.ones_like(cos_phi))
        torch.testing.assert_close(sin_phi, torch.zeros_like(sin_phi))


class TestRotationPrinciple:
    def test_each_half_rotates_by_axis_position_times_frequency(self) -> None:
        dim, theta_base = 8, 10000.0
        rope = Cartesian2DRoPE(dim, theta=theta_base)
        coords = torch.tensor([[[0.3, 0.7]]])
        cos_phi, sin_phi = rope(coords, grid_scale=10.0)
        query = torch.zeros(1, 2, 1, dim)
        query[..., 0::2] = 1.0
        rotated, _ = rope.apply_rotation(query, query.clone(), cos_phi, sin_phi)
        freqs = _freqs(dim, theta_base)
        phi = torch.cat((3.0 * freqs, 7.0 * freqs), dim=-1)
        torch.testing.assert_close(rotated[0, 0, 0, 0::2], torch.cos(phi), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(rotated[0, 0, 0, 1::2], torch.sin(phi), atol=1e-5, rtol=1e-5)

    def test_modulus_preserved_and_no_atan2_roundtrip(self) -> None:
        rope = Cartesian2DRoPE(16, theta=10000.0)
        coords = torch.tensor([[[0.2, 0.9], [0.4, 0.1], [0.8, 0.8]]])
        cos_phi, sin_phi = rope(coords, grid_scale=16.0)
        query = torch.randn(2, 3, 3, 16)
        key = torch.randn(2, 3, 3, 16)
        q_rot, k_rot = rope.apply_rotation(query, key, cos_phi, sin_phi)
        torch.testing.assert_close(q_rot.norm(dim=-1), query.norm(dim=-1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(k_rot.norm(dim=-1), key.norm(dim=-1), atol=1e-5, rtol=1e-5)

        cartesian = _ROPE_SRC.read_text(encoding="utf-8").split("class Cartesian2DRoPE", 1)[1]
        assert "atan2" not in cartesian
        assert "torch._dynamo.disable" not in cartesian
        assert ".item()" not in cartesian

    def test_resolve_c4_max_level(self) -> None:
        assert resolve_c4_max_level(224, 4, dim_topo=48) == 6
        assert resolve_c4_max_level(32, 4, dim_topo=24) == 3
        assert resolve_c4_max_level(2, 4, dim_topo=24) == 1
        with pytest.raises(ValueError):
            resolve_c4_max_level(224, 4, dim_topo=14, max_level_limit=6)
