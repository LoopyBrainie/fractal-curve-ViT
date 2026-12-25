"""QuadtreeCandidateGrid、extract_candidate_features、RegionScorer 与 UniformGridGenerator 契约测试。"""

from __future__ import annotations

import pytest
import torch

from fractal_curve_vit.models.quadtree_candidates import (
    QuadtreeCandidateGrid,
    RegionScorer,
    UniformGridGenerator,
    extract_candidate_features,
)


def test_quadtree_candidate_grid_counts_row_major_and_parent_child() -> None:
    grid = QuadtreeCandidateGrid(cand_min_level=1, cand_max_level=3, max_level=3)
    # 4 + 16 + 64 = 84
    assert grid.num_candidates == 84
    assert grid.norm_boxes.shape == (84, 4)
    assert grid.depths.shape == (84,)
    assert grid.paths.shape == (84, 3)
    assert grid.hilbert_order.shape == (84,)
    # 16 + 64 = 80 parent-child edges
    assert grid.parent_idx.shape == (80,)
    assert grid.child_idx.shape == (80,)

    # Level 1 row-major (gy, gx): (0,0), (0,1), (1,0), (1,1)
    torch.testing.assert_close(
        grid.norm_boxes[0], torch.tensor([0.0, 0.0, 0.5, 0.5])
    )
    torch.testing.assert_close(
        grid.norm_boxes[1], torch.tensor([0.5, 0.0, 1.0, 0.5])
    )
    torch.testing.assert_close(
        grid.norm_boxes[2], torch.tensor([0.0, 0.5, 0.5, 1.0])
    )
    torch.testing.assert_close(
        grid.norm_boxes[3], torch.tensor([0.5, 0.5, 1.0, 1.0])
    )

    # Every child box must be contained inside its parent box
    p_boxes = grid.norm_boxes[grid.parent_idx]
    c_boxes = grid.norm_boxes[grid.child_idx]
    assert torch.all(c_boxes[:, 0] >= p_boxes[:, 0] - 1e-6)
    assert torch.all(c_boxes[:, 1] >= p_boxes[:, 1] - 1e-6)
    assert torch.all(c_boxes[:, 2] <= p_boxes[:, 2] + 1e-6)
    assert torch.all(c_boxes[:, 3] <= p_boxes[:, 3] + 1e-6)

    # hilbert_order must be a valid permutation
    assert torch.equal(grid.hilbert_order.sort().values, torch.arange(84))


def test_extract_candidate_features_aligns_with_row_major_and_validates_bounds() -> None:
    feat = torch.arange(8 * 8, dtype=torch.float32).view(1, 1, 8, 8)
    cand = extract_candidate_features(feat, cand_min_level=1, cand_max_level=3)
    assert cand.shape == (1, 84, 1)
    # Level 3 (8x8) starts at offset 4 + 16 = 20 and equals row-major flatten
    torch.testing.assert_close(cand[0, 20:, 0], feat.reshape(-1))

    with pytest.raises(ValueError, match="2\\*\\*cand_max_level"):
        extract_candidate_features(feat, cand_min_level=1, cand_max_level=4)


def test_region_scorer_param_budget_and_no_global_bias() -> None:
    scorer = RegionScorer(dim=768, cand_min_level=1, cand_max_level=4)
    assert scorer.proj.bias is None
    total_params = sum(p.numel() for p in scorer.parameters())
    assert total_params < 3000
    assert total_params < 10_000  # A6 ceiling

    feats = torch.randn(2, 340, 768)
    depths = torch.randint(1, 5, (340,))
    scores = scorer(feats, depths)
    assert scores.shape == (2, 340)


def test_uniform_grid_generator_power_of_two() -> None:
    ug = UniformGridGenerator(grid_level=4, max_level=6)
    assert ug.num_tokens == 256
    assert ug.norm_boxes.shape == (256, 4)
    assert ug.paths.shape == (256, 6)
    assert torch.all(ug.depths == 4)
