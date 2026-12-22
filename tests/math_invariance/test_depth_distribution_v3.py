"""P_batch(d)：batch 深度分布（§14.12 L_skew 的输入）。

    P_batch(d) = count(depth==d, depth>=0) / Σ_d count

padding（depth<0）不计入；输出 [max_level+1] 概率向量，和为 1（全 padding 时全 0）。
纯张量计算，无 host 同步，可直接喂 R12AuxLoss.compute_l_skew。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.measure_auxiliary_loss import (
    R12AuxLoss,
    batch_depth_distribution,
)


def test_histogram_over_valid_depths() -> None:
    depths = torch.tensor([[0, 1, 1, 2, -1]])
    p = batch_depth_distribution(depths, max_level=2)
    torch.testing.assert_close(p, torch.tensor([0.25, 0.5, 0.25]), atol=1e-6, rtol=0)


def test_padding_excluded_and_sums_to_one() -> None:
    depths = torch.tensor([[0, -1, -1], [2, 2, -1]])
    p = batch_depth_distribution(depths, max_level=2)
    torch.testing.assert_close(p.sum(), torch.tensor(1.0), atol=1e-6, rtol=0)
    torch.testing.assert_close(p, torch.tensor([1 / 3, 0.0, 2 / 3]), atol=1e-6, rtol=1e-6)


def test_all_padding_returns_zeros() -> None:
    depths = torch.tensor([[-1, -1]])
    p = batch_depth_distribution(depths, max_level=2)
    torch.testing.assert_close(p, torch.zeros(3), atol=0, rtol=0)


def test_feeds_l_skew_and_zero_when_balanced() -> None:
    # 构造恰好等于 Q_balanced 的分布：L_skew 应为 0。
    from fractal_curve_vit.core.measure_auxiliary_loss import balanced_prior
    q = balanced_prior(2)
    loss = R12AuxLoss()
    torch.testing.assert_close(loss.compute_l_skew(q), torch.tensor(0.0), atol=1e-6, rtol=0)
    # 集中分布 → 正惩罚
    depths = torch.tensor([[0, 0, 0, 0]])
    p = batch_depth_distribution(depths, max_level=2)
    assert loss.compute_l_skew(p) > 0


def test_no_host_sync() -> None:
    import inspect
    src = inspect.getsource(batch_depth_distribution)
    assert ".item()" not in src and ".tolist()" not in src
