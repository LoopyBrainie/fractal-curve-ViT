"""DirectionAware RoPE 的独立闭式。

不与 V2 文件互比。公式来自 INVARIANTS §1.4.3 引用的可执行式::

    ω_k = base^{-2k/D}
    θ_{l,k} = base_angles[std_q_l] · ω_k + Δθ[depth, k]
    旋转当且仅当 l < depth
    R = [[cos θ, -sin θ], [sin θ, cos θ]]
    y = R x

文件头的 ``l <= depth`` 与这段审计代码不一致。本测试钉 ``l < depth``，
并钉 ``R @ x`` 而不是旧实现的 ``R^T @ x``。
"""

from __future__ import annotations

import math

import torch

from fractal_curve_vit.core.constants import GEOM_MAP_TABLE, NEXT_DIR_TABLE
from fractal_curve_vit.models.fractal_rope import DirectionAwareSubspacedRoPE


class _Levels:
    def __init__(self, paths: torch.Tensor, depths: torch.Tensor) -> None:
        self.paths = paths
        self.depths = depths


def _audited_inv_freq(dim: int, num_freqs: int, macro_ratio: float, macro_base: float, base: float) -> torch.Tensor:
    macro_count = int(num_freqs * macro_ratio)
    index = torch.arange(num_freqs, dtype=torch.float32)
    macro = macro_base ** (-2.0 * index[:macro_count] / dim)
    micro = base ** (-2.0 * index[macro_count:] / dim)
    return torch.cat((macro, micro))


def test_depth_zero_is_identity() -> None:
    rope = DirectionAwareSubspacedRoPE(dim=16, level_capacity=2)
    x = torch.randn(1, 2, 4, 16)
    levels = _Levels(
        torch.randint(0, 4, (1, 4, 2)),
        torch.zeros(1, 4, dtype=torch.long),
    )
    torch.testing.assert_close(rope(x, levels), x, atol=1e-6, rtol=1e-6)


def test_only_levels_strictly_below_depth_rotate() -> None:
    dim, max_level = 16, 2
    rope = DirectionAwareSubspacedRoPE(dim=dim, level_capacity=max_level)
    with torch.no_grad():
        rope.delta_theta.zero_()
    paths = torch.tensor([[[1, 2]]])
    depths = torch.tensor([[1]])
    x = torch.zeros(1, 1, 1, dim)
    x[..., 0::2] = 1.0
    out = rope(x, _Levels(paths, depths))

    subspace = dim // max_level
    direction = 0
    standard = int(GEOM_MAP_TABLE[direction, int(paths[0, 0, 0])])
    base_angles = torch.tensor([0.0, 0.5, 1.5, 1.0]) * math.pi
    inv_freq = _audited_inv_freq(dim, subspace // 2, 0.5, 1000.0, 10000.0)
    phi = base_angles[standard] * inv_freq
    active = out[0, 0, 0, :subspace].view(-1, 2)
    torch.testing.assert_close(active[:, 0], torch.cos(phi), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(active[:, 1], torch.sin(phi), atol=1e-5, rtol=1e-5)
    # 第 1 层不满足 l < depth，必须保持输入，不能按 l <= depth 一起旋转。
    torch.testing.assert_close(out[0, 0, 0, subspace:], x[0, 0, 0, subspace:], atol=1e-6, rtol=0)
    assert torch.sin(phi).abs().min() > 1e-3


def test_direction_recurrence_uses_next_dir_table() -> None:
    dim, max_level = 16, 2
    rope = DirectionAwareSubspacedRoPE(dim=dim, level_capacity=max_level)
    with torch.no_grad():
        rope.delta_theta.zero_()
    paths = torch.tensor([[[1, 3]]])
    depths = torch.tensor([[2]])
    subspace = dim // max_level
    x = torch.zeros(1, 1, 1, dim)
    x[..., subspace] = 1.0
    out = rope(x, _Levels(paths, depths))

    direction_0 = 0
    direction_1 = int(NEXT_DIR_TABLE[direction_0, int(paths[0, 0, 0])])
    standard_1 = int(GEOM_MAP_TABLE[direction_1, int(paths[0, 0, 1])])
    base_angles = torch.tensor([0.0, 0.5, 1.5, 1.0]) * math.pi
    inv_freq = _audited_inv_freq(dim, subspace // 2, 0.5, 1000.0, 10000.0)
    phi = base_angles[standard_1] * inv_freq
    second = out[0, 0, 0, subspace:subspace + 2]
    expected = torch.stack((torch.cos(phi[0]), torch.sin(phi[0])))
    torch.testing.assert_close(second, expected, atol=1e-5, rtol=1e-5)
