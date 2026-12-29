"""Stage 7 训练契约门禁：T1/T2/T3、参数严格二分、纯参数 EMA、Checkpoint 与精确树背包 DP η_bet。"""

from __future__ import annotations

from pathlib import Path

import torch

from fractal_curve_vit.core.constants import MEASURE_HOMOTOPY_END, SPLITTER_TEMP_END
from fractal_curve_vit.core.contract import (
    TrainConfig,
    TrainStepSchedule,
    derive_step_schedule,
    fractal_vit_config,
)
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.models.quadtree_candidates import QuadtreeCandidateGrid
from fractal_curve_vit.training import (
    ModelEMA,
    build_param_groups,
    compute_exact_tree_knapsack_eta_bet,
    eval_step,
    load_checkpoint,
    save_checkpoint,
    train_step,
)


def test_derive_step_schedule_and_canonical_eval() -> None:
    cfg = TrainConfig(total_steps=101, warmup_steps=10, base_lr=1e-3, min_lr_ratio=0.01)
    s0 = derive_step_schedule(0, cfg)
    assert s0.progress == 0.0
    assert s0.newton_tau == 1.0
    assert s0.noise_scale == 1.0
    assert s0.measure_beta == 0.0

    s_mid = derive_step_schedule(int(100 * MEASURE_HOMOTOPY_END), cfg)
    assert abs(s_mid.measure_beta - 1.0) < 1e-6

    s_end = derive_step_schedule(100, cfg)
    assert s_end.progress == 1.0
    assert abs(s_end.newton_tau - SPLITTER_TEMP_END) < 1e-6
    assert abs(s_end.noise_scale - 0.0) < 1e-6
    assert s_end.measure_beta == 1.0

    ce = TrainStepSchedule.canonical_eval()
    assert ce.newton_tau == SPLITTER_TEMP_END
    assert ce.noise_scale == 0.0
    assert ce.measure_beta == 1.0


def test_build_param_groups_exact_partition() -> None:
    cfg = fractal_vit_config(
        dim=64,
        heads=2,
        dim_head=32,
        num_classes=10,
        depth=2,
        pool="cls",
        rope_phys_ratio=0.50,
        use_tree_bias=True,
        use_attn_measure_bias=True,
    )
    model = FractalCurveViT(cfg)
    groups = build_param_groups(model, weight_decay=0.05)
    assert len(groups) == 2
    decay_ids = {id(p) for p in groups[0]["params"]}
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    all_trainable = {id(p) for p in model.parameters() if p.requires_grad}

    assert decay_ids.isdisjoint(no_decay_ids)
    assert (decay_ids | no_decay_ids) == all_trainable
    # 验证 cls_token, delta_omega, film_delta_gamma, depth_bias 全部在 no_decay
    assert id(model.cls_token) in no_decay_ids
    assert id(model.blocks[0].attention.rope_fractal.delta_omega) in no_decay_ids
    assert id(model.patch_embed.frame_film.film_delta_gamma.weight) in no_decay_ids
    assert id(model.region_scorer.depth_bias.weight) in no_decay_ids


def test_model_ema_excludes_buffers_and_applies_canonical_eval(tmp_path: Path) -> None:
    cfg = fractal_vit_config(dim=64, heads=2, dim_head=32, num_classes=10, depth=2, pool="measure")
    model = FractalCurveViT(cfg)
    ema = ModelEMA(model, decay=0.9)
    assert "measure_beta" not in ema.shadow

    # 模拟训练中期 measure_beta = 0.4
    model.apply_step_schedule(derive_step_schedule(12, TrainConfig(total_steps=101)))
    assert float(model.measure_beta.item()) < 1.0
    ema.update(model)

    ema_eval = ema.eval_model()
    assert float(ema_eval.measure_beta.item()) == 1.0
    assert abs(float(ema_eval.candidate_splitter.newton_tau.item()) - SPLITTER_TEMP_END) < 1e-6
    assert float(ema_eval.candidate_splitter.noise_scale.item()) == 0.0

    ckpt = tmp_path / "test_ckpt.pt"
    opt = torch.optim.AdamW(build_param_groups(model))
    save_checkpoint(ckpt, model, opt, ema=ema, step=12)

    model2 = FractalCurveViT(cfg)
    ema2 = ModelEMA(model2, decay=0.9)
    load_checkpoint(ckpt, model2, ema=ema2, apply_canonical_eval=True)
    assert float(model2.measure_beta.item()) == 1.0


def test_exact_tree_knapsack_dp_eta_bet() -> None:
    grid = QuadtreeCandidateGrid(min_level=1, max_capacity=4)
    # 边界 m=0 与 m=84 -> 1.0
    sig = torch.rand(2, grid.num_internal)
    is_s0 = torch.zeros(2, grid.num_internal, dtype=torch.bool)
    assert torch.allclose(
        compute_exact_tree_knapsack_eta_bet(sig, is_s0, grid.level_slices, 0),
        torch.ones(2),
    )
    is_s_all = torch.ones(2, grid.num_internal, dtype=torch.bool)
    assert torch.allclose(
        compute_exact_tree_knapsack_eta_bet(sig, is_s_all, grid.level_slices, 84),
        torch.ones(2),
    )
    # 最优单节点 m=1 时，选择最大加权收益 d=1 根须得 η_bet = 1.0
    sig_one = torch.zeros(1, grid.num_internal)
    sig_one[0, 2] = 10.0
    is_s_one = torch.zeros(1, grid.num_internal, dtype=torch.bool)
    is_s_one[0, 2] = True
    eta = compute_exact_tree_knapsack_eta_bet(sig_one, is_s_one, grid.level_slices, 1)
    assert abs(float(eta.item()) - 1.0) < 1e-5


def test_train_and_eval_step_closed_loop() -> None:
    cfg = fractal_vit_config(dim=64, heads=2, dim_head=32, num_classes=5, depth=2, pool="measure")
    model = FractalCurveViT(cfg)
    opt = torch.optim.AdamW(build_param_groups(model), lr=1e-3)
    imgs = torch.randn(3, 3, 64, 64)
    targets = torch.tensor([0, 2, 4], dtype=torch.long)

    sched = derive_step_schedule(0, TrainConfig(total_steps=10))
    t_out = train_step(model, opt, imgs, targets, schedule=sched, amp_dtype=None)
    assert t_out["skipped"] is False
    assert torch.isfinite(torch.tensor(t_out["loss"]))

    e_out = eval_step(model, imgs, targets, amp_dtype=None)
    assert 0.0 <= e_out["hard_pairwise_iou"] <= 1.0
    assert 0.0 <= e_out["eta_bet"] <= 1.0
    assert e_out["n_eff"] is not None and e_out["n_eff"] >= 1.0
    assert e_out["spatial_kl"] >= 0.0
