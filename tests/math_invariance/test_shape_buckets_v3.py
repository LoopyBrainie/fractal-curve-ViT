"""动态 K 的形状桶。

文档 §2.4::

    B = {128, 256, 512} ∪ {1024, 2048, 4096, 8192}
    K_bucket = min{b ∈ B : b >= K}
    K > max(B) → max(B)

参照实现不读模块默认值。64 不在文档集合里；4096 和 8192 在。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.utils.shape_stabilizer import ShapeStabilizer

DOCUMENTED_BUCKETS = (128, 256, 512, 1024, 2048, 4096, 8192)


def _reference(values: torch.Tensor) -> torch.Tensor:
    buckets = torch.tensor(DOCUMENTED_BUCKETS, dtype=torch.long)
    index = torch.searchsorted(buckets, values).clamp(max=len(DOCUMENTED_BUCKETS) - 1)
    return buckets[index]


def test_default_buckets_are_the_documented_set() -> None:
    stabilizer = ShapeStabilizer()
    assert tuple(stabilizer.buckets.tolist()) == DOCUMENTED_BUCKETS
    assert 64 not in stabilizer.buckets
    assert stabilizer._max_bucket == 8192


def test_quantization_matches_smallest_bucket_at_least_k() -> None:
    stabilizer = ShapeStabilizer()
    values = torch.tensor([1, 128, 129, 512, 513, 4096, 8192, 9000])
    expected = torch.tensor([128, 128, 256, 512, 1024, 4096, 8192, 8192])
    assert torch.equal(stabilizer.get_nearest_bucket(values), expected)
    assert torch.equal(stabilizer.get_nearest_bucket(values), _reference(values))


def test_exact_boundary_does_not_round_up() -> None:
    stabilizer = ShapeStabilizer()
    boundaries = torch.tensor(DOCUMENTED_BUCKETS)
    assert torch.equal(stabilizer.get_nearest_bucket(boundaries), boundaries)
