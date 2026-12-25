"""PatchEmbed 的层级路径来自区域几何，不来自调用方拼出来的行。

    q_l = bit(x, L - 1 - l) + 2 * bit(y, L - 1 - l)
    中心先量化到 2^L 网格。

深度写在末列。调用方的 ``to_levels_info`` 不能覆盖这条路径。
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
from fractal_curve_vit.models.fractal_path import quadrant_paths_from_regions
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed


class _Token:
    def __init__(self, box: tuple[int, int, int, int], depth: int) -> None:
        self.depth = depth
        self.region = SimpleNamespace(x1=box[0], y1=box[1], x2=box[2], y2=box[3])

    def to_levels_info(self, max_level: int) -> torch.Tensor:
        return torch.ones(max_level + 1, dtype=torch.long)


def test_levels_follow_region_centers_not_caller_rows() -> None:
    cfg = FractalViTConfig(
        channels=3,
        dim=8,
        heads=1,
        dim_head=8,
        num_classes=2,
        base_patch_size=4,
        conv_layers=1,
        use_batch_norm=False,
        rope_mode="none",
    )
    embed = HilbertNativePatchEmbed(cfg, derive_static_spec(cfg))
    images = torch.zeros(1, 3, 8, 8)
    boxes = [(0, 0, 1, 1), (6, 6, 7, 7)]
    splits = [
        SimpleNamespace(
            num_tokens=2,
            tokens=[_Token(boxes[0], 2), _Token(boxes[1], 5)],
        )
    ]
    output = embed(images, splits)
    cap = embed.level_capacity
    expected = quadrant_paths_from_regions(
        torch.tensor(boxes, dtype=torch.long),
        image_size=8,
        max_level=cap,
    )
    paths = output.levels_info[0, 1:, :cap]
    depths = output.levels_info[0, 1:, -1]
    assert torch.equal(paths, expected)
    assert torch.equal(depths, torch.tensor([2, 5]))
    assert torch.all(output.levels_info[0, 0, :cap] == -1)
