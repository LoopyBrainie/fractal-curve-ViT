"""Cartesian 2D RoPE — 架构公式，不是源实现的缩放错误。

架构要求
--------
1. ``θ = atan2(y, x)``
2. 第 i 对维度的相位是 ``φ_i = θ · θ_base^{-2i/D}``，不是 ``cos(θ) · freq``
3. 旋转矩阵保持模长：``||R q|| = ||q||``
4. 相对角恒等式：``cos(θ_j - θ_i) = cos θ_i cos θ_j + sin θ_i sin θ_j``
5. 频率基长度是 ``D/2``，并且 ``freq_0 = 1``

源 ``apply_rotation`` 把已经取过 cos/sin 的角再乘频率。那不是旋转，
``freq ≠ 1`` 时模长会被改写。本测试必须拒绝那种实现。
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from fractal_curve_vit.models.fractal_rope import Cartesian2DRoPE  # noqa: E402


def _freqs(dim: int, theta: float) -> torch.Tensor:
    index = torch.arange(dim // 2, dtype=torch.float32)
    return theta ** (-2.0 * index / dim)


class TestAngleDefinition:
    def test_forward_is_atan2(self) -> None:
        rope = Cartesian2DRoPE(8, theta=10000.0)
        coords = torch.tensor(
            [[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-0.4, 0.3], [0.2, -0.5]]]
        )
        cos_t, sin_t = rope(coords)
        expected = torch.atan2(coords[..., 1], coords[..., 0])
        torch.testing.assert_close(torch.atan2(sin_t, cos_t), expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(cos_t**2 + sin_t**2, torch.ones_like(cos_t), atol=1e-6, rtol=0)

    def test_relative_angle_identity(self) -> None:
        rope = Cartesian2DRoPE(4)
        coords = torch.tensor([[[0.2, 0.1], [-0.3, 0.8], [0.5, -0.2]]])
        cos_t, sin_t = rope(coords)
        cos_i = cos_t[:, :, None]
        cos_j = cos_t[:, None, :]
        sin_i = sin_t[:, :, None]
        sin_j = sin_t[:, None, :]
        relative = cos_i * cos_j + sin_i * sin_j
        theta = torch.atan2(coords[..., 1], coords[..., 0])
        expected = torch.cos(theta[:, :, None] - theta[:, None, :])
        torch.testing.assert_close(relative, expected, atol=1e-6, rtol=1e-6)

    def test_frequency_basis(self) -> None:
        dim, theta = 8, 1000.0
        rope = Cartesian2DRoPE(dim, theta=theta)
        assert rope.freqs.shape == (dim // 2,)
        torch.testing.assert_close(rope.freqs, _freqs(dim, theta), atol=1e-6, rtol=1e-6)
        assert rope.freqs[0].item() == 1.0

    def test_odd_dim_rejected(self) -> None:
        with pytest.raises(ValueError):
            Cartesian2DRoPE(7)


class TestRotationPrinciple:
    def test_each_pair_rotates_by_angle_times_frequency(self) -> None:
        dim, theta_base = 8, 10000.0
        rope = Cartesian2DRoPE(dim, theta=theta_base)
        theta = 0.7
        coords = torch.tensor([[[math.cos(theta), math.sin(theta)]]])
        cos_t, sin_t = rope(coords)
        query = torch.zeros(1, 2, 1, dim)
        query[..., 0::2] = 1.0
        rotated, _ = rope.apply_rotation(query, query.clone(), cos_t, sin_t)
        phi = theta * _freqs(dim, theta_base)
        torch.testing.assert_close(rotated[0, 0, 0, 0::2], torch.cos(phi), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(rotated[0, 0, 0, 1::2], torch.sin(phi), atol=1e-5, rtol=1e-5)

    def test_modulus_preserved_when_frequency_is_not_one(self) -> None:
        rope = Cartesian2DRoPE(16, theta=10000.0)
        coords = torch.tensor([[[0.2, 0.9], [-0.4, 0.1], [0.0, -1.0]]])
        cos_t, sin_t = rope(coords)
        query = torch.randn(2, 3, 3, 16)
        key = torch.randn(2, 3, 3, 16)
        q_rot, k_rot = rope.apply_rotation(query, key, cos_t, sin_t)
        torch.testing.assert_close(q_rot.norm(dim=-1), query.norm(dim=-1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(k_rot.norm(dim=-1), key.norm(dim=-1), atol=1e-5, rtol=1e-5)

    def test_rejects_source_scaling_bug(self) -> None:
        """源实现用 ``freq * cos(θ)``。那不是 ``cos(θ · freq)``，必须被本测试拒绝。"""
        dim = 8
        rope = Cartesian2DRoPE(dim, theta=10000.0)
        theta = 1.1
        coords = torch.tensor([[[math.cos(theta), math.sin(theta)]]])
        cos_t, sin_t = rope(coords)
        query = torch.zeros(1, 1, 1, dim)
        query[..., 0] = 1.0
        rotated, _ = rope.apply_rotation(query, query.clone(), cos_t, sin_t)
        freqs = _freqs(dim, 10000.0)
        buggy = freqs * math.cos(theta)
        assert not torch.allclose(rotated[0, 0, 0, 0::2], buggy, atol=1e-3, rtol=1e-3)

    def test_dimension_must_match_registered_basis(self) -> None:
        rope = Cartesian2DRoPE(8)
        coords = torch.zeros(1, 2, 2)
        cos_t, sin_t = rope(coords)
        query = torch.randn(1, 1, 2, 4)
        with pytest.raises(ValueError):
            rope.apply_rotation(query, query, cos_t, sin_t)


class TestGpuContract:
    def test_no_host_sync_in_module(self) -> None:
        source = Path(
            "/home/brra1n0/myProject/fractal-curve-ViT/src/fractal_curve_vit/models/fractal_rope.py"
        ).read_text()
        cartesian = source.split("class Cartesian2DRoPE", 1)[1]
        assert "torch._dynamo.disable" not in cartesian
        assert ".item()" not in cartesian
