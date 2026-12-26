"""H1SS 公理 A1 与 A5。

A1: kernel=5、padding=2 的 Conv1d，在 Hilbert 序上平滑。初始中心 tap 为 1，其余为 0。
A5: K 只能来自 HMFT_K_HARD_GLOBAL_POOL，不能在 splitter 里写死 8。
"""

from __future__ import annotations

from pathlib import Path

import torch

from fractal_curve_vit.core.constants import (
    HMFT_K_HARD_GLOBAL_POOL,
    LEARNABLE_QUOTA_ENABLED,
    QUOTA_ENTROPY_WEIGHT,
)
from fractal_curve_vit.models.hilbert_splitter import (
    HilbertOptimalSplitter,
    HilbertScoreSmoother,
)


def test_identity_kernel_leaves_scores_unchanged() -> None:
    smoother = HilbertScoreSmoother()
    weight = smoother.conv.weight.detach().reshape(-1)
    torch.testing.assert_close(weight, torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0]))
    assert smoother.conv.bias is None
    scores = torch.tensor([[1.5, -2.0, 0.25, 4.0, 0.0, 3.0]])
    torch.testing.assert_close(smoother(scores), scores, atol=1e-6, rtol=1e-6)


def test_conv_runs_in_hilbert_order_not_raster_order() -> None:
    smoother = HilbertScoreSmoother()
    with torch.no_grad():
        smoother.conv.weight.zero_()
        smoother.conv.weight[0, 0, 1] = 1.0
    scores = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
    order = torch.tensor([[0, 2, 1, 4, 3]])
    got = smoother(scores, hilbert_order=order)
    # ordered = [1, 3, 2, 5, 4]; left neighbor after pad: [0, 1, 3, 2, 5]
    # scatter back by order: [0, 3, 1, 5, 2]
    torch.testing.assert_close(got, torch.tensor([[0.0, 3.0, 1.0, 5.0, 2.0]]), atol=1e-6, rtol=1e-6)


def test_splitter_k_comes_from_constant_and_selects_that_many() -> None:
    assert HMFT_K_HARD_GLOBAL_POOL == 8
    splitter = HilbertOptimalSplitter(k=HMFT_K_HARD_GLOBAL_POOL)
    assert splitter.k == HMFT_K_HARD_GLOBAL_POOL
    source = Path(
        "/home/brra1n0/myProject/fractal-curve-ViT/src/fractal_curve_vit/models/hilbert_splitter.py"
    ).read_text()
    assert "K = 8" not in source
    scores = torch.arange(10, dtype=torch.float32).unsqueeze(0)
    mask = splitter(scores, hard=True)
    assert int(mask.sum()) == HMFT_K_HARD_GLOBAL_POOL
    assert torch.equal(mask[0, -8:], torch.ones(8))


def test_logit_scale_starts_at_one() -> None:
    splitter = HilbertOptimalSplitter(k=HMFT_K_HARD_GLOBAL_POOL)
    torch.testing.assert_close(splitter.logit_scale.exp(), torch.ones(()), atol=1e-6, rtol=1e-6)


def test_quota_constants_match_axiom_a4() -> None:
    assert LEARNABLE_QUOTA_ENABLED is True
    assert QUOTA_ENTROPY_WEIGHT == 0.1


def test_temperature_buffer_persistent_and_edge_valid_masks() -> None:
    from fractal_curve_vit.models.hilbert_splitter import _gumbel_ste_with_probs

    splitter = HilbertOptimalSplitter(k=HMFT_K_HARD_GLOBAL_POOL)
    assert "temperature" in splitter.state_dict()
    ret = splitter.set_temperature(torch.tensor(0.45, dtype=torch.float64))
    assert ret is splitter.temperature
    assert splitter.temperature.dtype == torch.float32
    torch.testing.assert_close(splitter.temperature, torch.tensor(0.45))
    splitter.set_temperature(0.1)
    torch.testing.assert_close(splitter.temperature, torch.tensor(0.3))

    # k_eff >= n_cand with valid_mask still gives finite non-zero gradients
    logits = torch.randn(1, 6, requires_grad=True)
    valid = torch.tensor([[True, True, True, True, False, False]])
    mask_ste, _, soft = _gumbel_ste_with_probs(logits, k=8, tau=0.5, hard=True, valid_mask=valid)
    assert soft[0, 4:].abs().max().item() == 0.0
    assert mask_ste[0, 4:].abs().max().item() == 0.0
    (mask_ste * torch.arange(6, dtype=torch.float32)).sum().backward()
    assert logits.grad is not None and logits.grad[0, :4].abs().sum() > 0

    # n_valid == 0 returns exact zeros
    z_mask, _, z_soft = _gumbel_ste_with_probs(
        logits.detach(), k=4, tau=0.5, hard=True, valid_mask=torch.zeros_like(valid)
    )
    assert torch.equal(z_mask, torch.zeros_like(logits))
    assert torch.equal(z_soft, torch.zeros_like(logits))
