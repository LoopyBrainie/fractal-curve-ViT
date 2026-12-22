"""A7 Multi-Resolution Coherence：块尺寸必须是 2 的幂。

best-practice A1–A7 的 A7（INVARIANTS §1.7 遗漏，用户裁定补回）。
HMFT_BLOCK_SIZES=(8,16,32,64,128) 全部是 2^k，保证 Hilbert 方形网格
（2 幂约束）在每个块尺度上成立。
"""

from __future__ import annotations

from fractal_curve_vit.core.constants import HMFT_BLOCK_SIZES, HMFT_MIN_IMAGE_SIZE


def test_block_sizes_are_powers_of_two() -> None:
    assert HMFT_BLOCK_SIZES == (8, 16, 32, 64, 128)
    for h in HMFT_BLOCK_SIZES:
        assert h > 0 and (h & (h - 1)) == 0, f"{h} 不是 2 的幂"


def test_min_image_supports_smallest_block_with_k_cells() -> None:
    # 最小块 h=8 时，N=32 → n_h=n_w=4（2 幂），n_cells=16 ≥ K=8。
    h_min = min(HMFT_BLOCK_SIZES)
    n = HMFT_MIN_IMAGE_SIZE // h_min
    assert n > 0 and (n & (n - 1)) == 0
    assert n * n >= 8
