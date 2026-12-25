"""QuadtreeCandidateGrid、extract_candidate_features、RegionScorer 与 UniformGridGenerator 契约测试。"""

from __future__ import annotations

import torch

from fractal_curve_vit.models.quadtree_candidates import (
    QuadtreeCandidateGrid,
    RegionScorer,
    UniformGridGenerator,
    extract_candidate_features,
)


def test_quadtree_candidate_grid_counts_row_major_and_parent_child() -> None:
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=3, level_capacity=3)
    assert grid.num_candidates == 84
    assert grid.norm_boxes.shape == (84, 4)
    assert grid.depths.shape == (84,)
    assert grid.paths.shape == (84, 3)
    assert grid.hilbert_order.shape == (84,)
    assert grid.parent_idx.shape == (80,)
    assert grid.child_idx.shape == (80,)

    torch.testing.assert_close(grid.norm_boxes[0], torch.tensor([0.0, 0.0, 0.5, 0.5]))
    torch.testing.assert_close(grid.norm_boxes[1], torch.tensor([0.5, 0.0, 1.0, 0.5]))
    torch.testing.assert_close(grid.norm_boxes[2], torch.tensor([0.0, 0.5, 0.5, 1.0]))
    torch.testing.assert_close(grid.norm_boxes[3], torch.tensor([0.5, 0.5, 1.0, 1.0]))

    p_boxes = grid.norm_boxes[grid.parent_idx]
    c_boxes = grid.norm_boxes[grid.child_idx]
    assert torch.all(c_boxes[:, 0] >= p_boxes[:, 0] - 1e-6)
    assert torch.all(c_boxes[:, 1] >= p_boxes[:, 1] - 1e-6)
    assert torch.all(c_boxes[:, 2] <= p_boxes[:, 2] + 1e-6)
    assert torch.all(c_boxes[:, 3] <= p_boxes[:, 3] + 1e-6)

    assert torch.equal(grid.hilbert_order.sort().values, torch.arange(84))


def test_extract_candidate_features_aligns_with_row_major_and_static_full_capacity() -> None:
    feat = torch.arange(8 * 8, dtype=torch.float32).view(1, 1, 8, 8)
    cand = extract_candidate_features(feat, min_level=1, max_capacity=3)
    assert cand.shape == (1, 84, 1)
    torch.testing.assert_close(cand[0, 20:, 0], feat.reshape(-1))

    # 三级变量契约：超过分辨率的层不抛 ValueError，固定输出静态满容量 340
    cand_full = extract_candidate_features(feat, min_level=1, max_capacity=4)
    assert cand_full.shape == (1, 340, 1)


def test_region_scorer_param_budget_and_no_global_bias() -> None:
    scorer = RegionScorer(dim=768, min_level=1, max_capacity=4)
    assert scorer.proj.bias is None
    total_params = sum(p.numel() for p in scorer.parameters())
    assert total_params < 3000
    assert total_params < 10_000

    feats = torch.randn(2, 340, 768)
    depths = torch.randint(1, 5, (340,))
    scores = scorer(feats, depths)
    assert scores.shape == (2, 340)


def test_uniform_grid_generator_power_of_two() -> None:
    ug = UniformGridGenerator(grid_level=4, level_capacity=6)
    assert ug.num_tokens == 256
    assert ug.norm_boxes.shape == (256, 4)
    assert ug.paths.shape == (256, 6)
    assert torch.all(ug.depths == 4)
