"""1.5-entmax 与可选 H-Entmax splitter。

架构要求的是 Tsallis 1.5-entmax，不是源仓库那条不满足变分定义的 CSS 迭代。
入口 logits 钳到 [-10, 10]。选择流是 Linear + Hilbert 深度可分离卷积，
再沿 token 维做 entmax，对通道取均值后 top-k。padding（depth < 0）不入选。
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.autograd import gradcheck

from fractal_curve_vit.models.hilbert_entmax import (
    HilbertLocalComplexity,
    HilbertOrderedEntmaxSplitter,
    entmax_1_5,
)

_SOURCE = Path(__file__).resolve().parents[2] / "src/fractal_curve_vit/models/hilbert_entmax.py"


def test_entmax15_matches_threshold_characterization() -> None:
    peaked = torch.tensor([2.0, 0.0, 0.0])
    torch.testing.assert_close(entmax_1_5(peaked, dim=0), torch.tensor([1.0, 0.0, 0.0]))

    uniform = torch.zeros(4)
    torch.testing.assert_close(entmax_1_5(uniform, dim=0), torch.full((4,), 0.25))

    shifted = peaked + 3.0
    torch.testing.assert_close(entmax_1_5(shifted, dim=0), entmax_1_5(peaked, dim=0))

    outside = torch.tensor([12.0, -11.0, 0.0])
    clamped = outside.clamp(-10.0, 10.0)
    torch.testing.assert_close(entmax_1_5(outside, dim=0), entmax_1_5(clamped, dim=0))

    flipped = peaked.flip(0)
    torch.testing.assert_close(entmax_1_5(flipped, dim=0), entmax_1_5(peaked, dim=0).flip(0))

    softmax = torch.softmax(peaked, dim=0)
    sparse = entmax_1_5(peaked, dim=0)
    assert torch.count_nonzero(sparse == 0) > torch.count_nonzero(softmax == 0)
    assert sparse.sum().item() == 1.0 or torch.isclose(sparse.sum(), torch.tensor(1.0))


def test_entmax15_is_a_simplex_map_on_batches() -> None:
    logits = torch.randn(2, 5, 3)
    mapped = entmax_1_5(logits, dim=1)
    assert mapped.shape == logits.shape
    assert torch.all(mapped >= 0)
    torch.testing.assert_close(mapped.sum(dim=1), torch.ones(2, 3), atol=1e-5, rtol=1e-5)


def test_entmax15_jacobian_matches_finite_differences() -> None:
    logits = torch.tensor([[0.2, -0.1, 0.05, 0.0]], dtype=torch.float64, requires_grad=True)

    def mapping(value: torch.Tensor) -> torch.Tensor:
        return entmax_1_5(value, dim=-1)

    assert gradcheck(mapping, (logits,), eps=1e-6, atol=1e-5, rtol=1e-4)

    sparse = torch.tensor([2.0, 0.0, 0.0], requires_grad=True)
    entmax_1_5(sparse, dim=0).sum().backward()
    assert sparse.grad is not None
    torch.testing.assert_close(sparse.grad[1:], torch.zeros(2))


def test_hilbert_conv_mixes_curve_neighbors_not_raster_order() -> None:
    layer = HilbertLocalComplexity(dim=1)
    with torch.no_grad():
        layer.depthwise.weight.zero_()
        layer.depthwise.weight[0, 0, 3] = 1.0
        layer.pointwise.weight.copy_(torch.eye(1).unsqueeze(-1))
    features = torch.tensor([1.0, 2.0, 3.0, 4.0]).view(1, 4, 1)
    order = torch.tensor([[0, 2, 1, 3]])
    restored = layer(features, order)
    torch.testing.assert_close(restored.view(4), torch.tensor([3.0, 4.0, 2.0, 0.0]))
    assert layer.depthwise.groups == 1
    assert layer.depthwise.kernel_size == (5,)
    assert layer.depthwise.padding == (2,)


def test_splitter_is_projection_plus_complexity_then_topk() -> None:
    splitter = HilbertOrderedEntmaxSplitter(dim=1)
    with torch.no_grad():
        splitter.feature_proj.weight.copy_(torch.eye(1))
        splitter.complexity.depthwise.weight.zero_()
        splitter.complexity.pointwise.weight.zero_()
    features = torch.tensor([2.0, 0.0, 0.0, -1.0]).view(1, 4, 1)
    order = torch.arange(4).view(1, 4)
    depths = torch.zeros(1, 4, dtype=torch.long)
    mask, scores = splitter(features, order, depths, k=1)
    torch.testing.assert_close(scores, torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
    assert torch.equal(mask, torch.tensor([[True, False, False, False]]))

    depths[0, 0] = -1
    mask_pad, _ = splitter(features, order, depths, k=1)
    assert not bool(mask_pad[0, 0])
    assert int(mask_pad.sum()) == 1


def test_score_grad_firewall_is_unconditional() -> None:
    splitter = HilbertOrderedEntmaxSplitter(dim=1, enable_grad_firewall=True)
    with torch.no_grad():
        splitter.feature_proj.weight.copy_(torch.eye(1))
        splitter.complexity.depthwise.weight.zero_()
        splitter.complexity.pointwise.weight.zero_()
    features = torch.tensor([0.2, -0.1, 0.05]).view(1, 3, 1)
    order = torch.arange(3).view(1, 3)
    depths = torch.zeros(1, 3, dtype=torch.long)

    def feature_grad(incoming: float) -> torch.Tensor:
        leaf = features.detach().clone().requires_grad_(True)
        _, scores = splitter(leaf, order, depths, k=1)
        grad = torch.zeros_like(scores)
        grad[0, 0] = incoming
        scores.backward(grad)
        assert leaf.grad is not None
        return leaf.grad.detach().clone()

    clamped = feature_grad(10.0)
    assert clamped.abs().sum() > 0
    torch.testing.assert_close(feature_grad(100.0), clamped)
    nan_grad = feature_grad(float("nan"))
    assert torch.isfinite(nan_grad).all()
    assert int(splitter.nonfinite_grad_count) >= 1

    source = _SOURCE.read_text()
    assert ".item()" not in source
    assert "@torch._dynamo.disable" not in source
    assert "print(" not in source


def test_entmax15_valid_mask_blocks_clamp_leakage_and_raw_scores_scale() -> None:
    logits_clean = torch.tensor([[1.0, 0.2, -0.5, 0.0, 0.0]])
    logits_poison = torch.tensor([[1.0, 0.2, -0.5, 1e3, -1e3]])
    valid = torch.tensor([[True, True, True, False, False]])
    out_clean = entmax_1_5(logits_clean, dim=-1, valid_mask=valid)
    out_poison = entmax_1_5(logits_poison, dim=-1, valid_mask=valid)
    torch.testing.assert_close(out_clean, out_poison)
    assert out_clean[0, 3:].abs().max().item() == 0.0
    torch.testing.assert_close(out_clean[0, :3].sum(), torch.tensor(1.0), atol=1e-5, rtol=1e-5)

    # All-invalid row stays finite zeros
    zero_out = entmax_1_5(logits_poison, dim=-1, valid_mask=torch.zeros_like(valid))
    assert torch.equal(zero_out, torch.zeros_like(logits_poison))

    # 4-tuple return + forward() mask isolation + raw_scores L_tree magnitude
    from fractal_curve_vit.core.measure_auxiliary_loss import R12AuxLoss

    torch.manual_seed(0)
    splitter = HilbertOrderedEntmaxSplitter(dim=8)
    features = torch.randn(2, 12, 8)
    poisoned = features.clone()
    valid_cand = torch.tensor([True] * 8 + [False] * 4)
    poisoned[:, ~valid_cand, :] = 1e3
    order = torch.arange(12).expand(2, -1)
    depths = torch.ones(2, 12, dtype=torch.long)

    m1, sel1, sp1, raw1 = splitter.select_topk_ste_with_probs(
        features, order, depths, k=4, valid_mask=valid_cand
    )
    m2, sel2, sp2, raw2 = splitter.select_topk_ste_with_probs(
        poisoned, order, depths, k=4, valid_mask=valid_cand
    )
    assert torch.equal(m1[:, valid_cand], m2[:, valid_cand])
    assert torch.equal(sel1, sel2)
    assert (sp1[:, valid_cand] - sp2[:, valid_cand]).abs().max().item() == 0.0
    assert (raw1[:, valid_cand] - raw2[:, valid_cand]).abs().max().item() == 0.0
    assert sp1[:, ~valid_cand].abs().max().item() == 0.0

    fm1, fs1 = splitter(features, order, depths, k=4, valid_mask=valid_cand)
    fm2, fs2 = splitter(poisoned, order, depths, k=4, valid_mask=valid_cand)
    assert torch.equal(fm1, fm2)
    assert (fs1[:, valid_cand] - fs2[:, valid_cand]).abs().max().item() == 0.0

    l_tree = R12AuxLoss().compute_l_tree(raw1[:, :4], raw1[:, 4:8])
    assert torch.isfinite(l_tree)
    assert l_tree.item() > 1e-3
