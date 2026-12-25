"""旋转矩阵保持 FP32。

文档 §2.2 把旋转矩阵标成 FP32，理由是 ``cos(θ)`` 和 ``sin(θ)`` 数值病态。
这不是把输入也强制成 FP32。低精度输入下，旋转角仍用 FP32 计算，
再应用到输入 dtype。

参照实现按 §1.4.3 的频率公式自己算 FP32 角，不读取模块内部旋转张量。
"""

from __future__ import annotations

import math

import torch

from fractal_curve_vit.core.constants import GEOM_MAP_TABLE
from fractal_curve_vit.models.fractal_rope import DirectionAwareSubspacedRoPE


class _Levels:
    def __init__(self, paths: torch.Tensor, depths: torch.Tensor) -> None:
        self.paths = paths
        self.depths = depths


def test_low_precision_input_still_uses_fp32_rotation() -> None:
    dim, max_level = 16, 2
    rope = DirectionAwareSubspacedRoPE(dim=dim, level_capacity=max_level)
    with torch.no_grad():
        rope.delta_theta.zero_()
    paths = torch.tensor([[[1, 0]]])
    depths = torch.tensor([[1]])
    x = torch.zeros(1, 1, 1, dim, dtype=torch.bfloat16)
    x[..., 0::2] = 1
    out = rope(x, _Levels(paths, depths))

    subspace = dim // max_level
    direction = 0
    standard = int(GEOM_MAP_TABLE[direction, int(paths[0, 0, 0])])
    base = torch.tensor([0.0, 0.5, 1.5, 1.0], dtype=torch.float32) * math.pi
    index = torch.arange(subspace // 2, dtype=torch.float32)
    macro_count = int((subspace // 2) * 0.5)
    macro = 1000.0 ** (-2.0 * index[:macro_count] / dim)
    micro = 10000.0 ** (-2.0 * index[macro_count:] / dim)
    phi = base[standard] * torch.cat((macro, micro))
    expected = torch.stack((torch.cos(phi), torch.sin(phi)), dim=-1).reshape(-1)
    got = out[0, 0, 0, :subspace].to(dtype=torch.float32)
    torch.testing.assert_close(got, expected.to(dtype=torch.bfloat16).to(dtype=torch.float32))
    assert out.dtype == torch.bfloat16
    assert rope.inv_freq.dtype == torch.float32
