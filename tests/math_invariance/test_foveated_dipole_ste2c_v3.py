"""合成中心凹偶极基准：验证 STE-2c 驱动目标象限分裂召回率 > 90%。"""

from __future__ import annotations

import torch

from fractal_curve_vit.models.hilbert_splitter import (
    HilbertOptimalSplitter,
    attach_ste2c_counterfactual,
)
from fractal_curve_vit.models.quadtree_candidates import QuadtreeCandidateGrid


def test_foveated_dipole_ste2c_recall_over_90_percent() -> None:
    torch.manual_seed(123)
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    splitter = HilbertOptimalSplitter(k=7, m_budget=1)  # 只允许分裂 1 个 d=1 根象限
    splitter.train()
    splitter.set_schedule(newton_tau=0.5, noise_scale=0.0)

    n_trials = 64
    hits = 0
    for trial in range(n_trials):
        target_q = trial % 4
        # 4 个 d=1 根特征均为 0；只有 target_q 的 4 个 d=2 子节点含高幅偶极 (+1, -1, +1, -1)
        x_all = torch.zeros(1, grid.num_candidates, 8)
        children = grid.child_idx[target_q]  # 4 个 d=2 子节点
        for j, c_idx in enumerate(children.tolist()):
            val = 1.0 if (j % 2 == 0) else -1.0
            x_all[0, c_idx, :] = val
            # 同样传播到其孙代（保持 Φ_c 偶极信号一致）
            if c_idx < grid.num_internal:
                for g_idx in grid.child_idx[c_idx].tolist():
                    x_all[0, g_idx, :] = val
                    if g_idx < grid.num_internal:
                        x_all[0, grid.child_idx[g_idx], :] = val

        # 探针偏好偶数子象限（模拟类别特征）
        w_ch = torch.full((1, grid.num_internal, 4), 0.25)
        w_ch[0, target_q] = torch.tensor([0.45, 0.05, 0.45, 0.05])

        scores = torch.zeros(1, grid.num_candidates, requires_grad=True)
        dec = splitter(scores, grid)
        x_tilde = attach_ste2c_counterfactual(x_all, dec, w_ch, grid)

        # 任务损失鼓励输出均值接近 +1.0（仅分裂 target_q 可通过探针选中 +1 偶极子叶）
        target_vec = torch.ones(8)
        loss = ((x_tilde.mean(dim=1) - target_vec) ** 2).sum()
        loss.backward()
        assert scores.grad is not None
        # 负梯度最大（即最应增大分裂 logit）的 d=1 节点必须命中 target_q
        best_q = int((-scores.grad[0, :4]).argmax().item())
        if best_q == target_q:
            hits += 1

    recall = hits / float(n_trials)
    assert recall > 0.90, f"Foveated dipole STE-2c recall={recall:.3f} <= 0.90"
