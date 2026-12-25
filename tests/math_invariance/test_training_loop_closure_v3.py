"""端到端训练闭环与消融契约验收测试（CUJ 1 / CUJ 2 / CUJ 4）。

覆盖：
- CUJ 1: Stage 0 单 batch 32x32 过拟合（task_loss < 0.05, acc == 1.0），
  首步所有训练参数 grad is not None，5 步窗口梯度幅值 > 0，R12 权重为固定正 buffer。
- CUJ 2: AMP BF16/FP16 前向零 dtype 报错且 logits 为 FP32；
  注入 +inf 梯度触发 NaNGuard.is_healthy == False、权重不变、GradScaler 2048 -> 1024。
- CUJ 4: vit_baseline_config vs fractal_vit_config、全 rope_mode 与 splitter_type 切换
  （含 rope_mode="fractal" 在 dim_head=32/64, max_level=3/6 下可用）、
  use_pattern_plugin=True 时 padding 扰动对 logits 影响为 0.0。
"""

from __future__ import annotations

import pytest
import torch

from fractal_curve_vit import (
    FractalCurveViT,
    fractal_vit_config,
    vit_baseline_config,
)
from fractal_curve_vit.core.levels_info import LevelsInfo
from fractal_curve_vit.core.measure_auxiliary_loss import R12AuxLoss
from fractal_curve_vit.models.manifold_attention import attention_mask_from_depths
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed
from fractal_curve_vit.training import build_param_groups, fractal_grad_scaler, train_step
from fractal_curve_vit.utils.nan_guard import NaNGuard


def _small_model(**overrides) -> FractalCurveViT:
    defaults = dict(
        dim=32,
        heads=1,
        dim_head=32,
        mlp_dim=64,
        num_classes=4,
        depth=2,
        max_level=4,
        channels=3,
        base_patch_size=4,
        conv_layers=2,
        splitter_type="h1ss",
        cand_min_level=1,
        cand_max_level=2,
        num_tokens_k=8,
        use_lca_bias=True,
        use_pattern_plugin=True,
        use_value_ste_gate=True,
        use_final_norm=True,
        use_embed_rope=False,
        enable_nan_grad_hooks=False,
    )
    defaults.update(overrides)
    embed = HilbertNativePatchEmbed(
        channels=defaults.pop("channels"),
        dim=defaults["dim"],
        base_patch_size=defaults.pop("base_patch_size"),
        max_level=defaults["max_level"],
        conv_layers=defaults.pop("conv_layers"),
        use_batch_norm=False,
        use_embed_rope=defaults.pop("use_embed_rope"),
        enable_nan_grad_hooks=defaults["enable_nan_grad_hooks"],
    )
    return FractalCurveViT(patch_embed=embed, **defaults)


def test_cuj1_stage0_single_batch_overfit_and_grad_flow() -> None:
    torch.manual_seed(42)
    model = _small_model()
    model.train()
    r12 = R12AuxLoss(min_level=1, prior_type="uniform")
    assert not any(p.requires_grad for p in r12.parameters())
    assert r12.alpha_tree.item() > 0.0
    assert r12.alpha_skew.item() > 0.0

    groups = build_param_groups(model, weight_decay=0.05)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.05
    assert groups[1]["weight_decay"] == 0.0
    # 确认 bias / cls_token / _residual_gate / smoother.conv.weight 在 no_decay 组
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    assert id(model.cls_token) in no_decay_ids
    assert id(model.candidate_splitter.smoother.conv.weight) in no_decay_ids

    optimizer = torch.optim.AdamW(groups, lr=5e-3)
    images = torch.randn(4, 3, 32, 32)
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    # 5 步窗口梯度监测（确保每个 trainable 参数均收到有效梯度）
    seen_nonzero: dict[str, bool] = {
        name: False for name, p in model.named_parameters() if p.requires_grad
    }
    first_step_all_present = True
    metrics: dict[str, float | bool] = {}

    for step in range(80):
        metrics = train_step(
            model,
            optimizer,
            images,
            targets,
            aux_loss=r12,
            progress=min(step / 80.0, 1.0),
        )
        assert not metrics["skipped"]
        if step == 0:
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is None:
                    first_step_all_present = False
        if step < 5:
            for name, p in model.named_parameters():
                if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0:
                    seen_nonzero[name] = True

    assert first_step_all_present, "step-1 had trainable params with grad=None"
    assert all(seen_nonzero.values()), (
        "params with zero grad in first 5 steps: "
        + str([k for k, v in seen_nonzero.items() if not v])
    )
    assert float(metrics["task_loss"]) < 0.05

    model.eval()
    with torch.no_grad():
        preds = model.forward_image_adaptive(images).logits.argmax(dim=-1)
    assert (preds == targets).all()


@pytest.mark.parametrize("amp_dtype", [torch.bfloat16, torch.float16])
def test_cuj2_amp_forward_produces_fp32_logits(amp_dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    model = _small_model().eval()
    images = torch.randn(2, 3, 32, 32)
    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=amp_dtype, enabled=True):
        stats = model.forward_image_adaptive(images)
    assert stats.logits.dtype == torch.float32
    assert torch.isfinite(stats.logits).all()


def test_cuj2_nan_guard_skips_step_and_scaler_backs_off() -> None:
    torch.manual_seed(0)
    model = _small_model()
    model.train()
    optimizer = torch.optim.AdamW(build_param_groups(model, weight_decay=0.01), lr=1e-3)
    scaler = fractal_grad_scaler(enabled=True, device="cpu")
    assert scaler is not None
    assert scaler.get_scale() == 2048.0
    guard = NaNGuard(skip_on_nan=True)

    weight_before = model.head.weight.detach().clone()

    # 注入 +inf 梯度钩子，验证未被静默吞掉，且触发 NaNGuard + GradScaler 回退
    handle = model.head.weight.register_hook(
        lambda g: torch.full_like(g, float("inf"))
    )
    try:
        images = torch.randn(2, 3, 32, 32)
        targets = torch.tensor([0, 1], dtype=torch.long)
        metrics = train_step(
            model,
            optimizer,
            images,
            targets,
            scaler=scaler,
            nan_guard=guard,
        )
    finally:
        handle.remove()

    assert metrics["skipped"] is True
    assert guard.issue_count >= 1
    torch.testing.assert_close(model.head.weight.detach(), weight_before)
    assert scaler.get_scale() == 1024.0


def test_cuj4_configs_and_ablation_switches() -> None:
    base_cfg = vit_baseline_config(
        dim=32, heads=1, dim_head=32, num_classes=4, depth=1, max_level=4, uniform_grid_level=2
    )
    frac_cfg = fractal_vit_config(
        dim=32,
        heads=1,
        dim_head=32,
        num_classes=4,
        depth=1,
        max_level=4,
        cand_min_level=1,
        cand_max_level=2,
        num_tokens_k=8,
    )
    embed_base = HilbertNativePatchEmbed(
        channels=3, dim=32, base_patch_size=4, max_level=4, conv_layers=2, use_batch_norm=False
    )
    embed_frac = HilbertNativePatchEmbed(
        channels=3, dim=32, base_patch_size=4, max_level=4, conv_layers=2, use_batch_norm=False
    )
    base_model = FractalCurveViT(config=base_cfg, patch_embed=embed_base)
    frac_model = FractalCurveViT(config=frac_cfg, patch_embed=embed_frac)
    images = torch.randn(2, 3, 32, 32)

    out_base = base_model.forward_image_adaptive(images)
    out_frac = frac_model.forward_image_adaptive(images)
    assert out_base.logits.shape == (2, 4)
    assert out_frac.logits.shape == (2, 4)
    assert torch.equal(out_base.num_tokens, torch.tensor([16, 16]))
    assert torch.equal(out_frac.num_tokens, torch.tensor([8, 8]))

    # 所有 rope_mode 组合均可前向
    for rope_mode in ("dual", "axial_2d", "fractal", "none"):
        m = _small_model(rope_mode=rope_mode, depth=1)
        st = m.forward_image_adaptive(images)
        assert torch.isfinite(st.logits).all()

    # rope_mode="fractal" 在 dim_head=32/64, max_level=3/6 下不崩且正常前向
    for dh in (32, 64):
        for ml in (3, 6):
            m = _small_model(
                dim=dh,
                heads=1,
                dim_head=dh,
                max_level=ml,
                rope_mode="fractal",
                depth=1,
                cand_min_level=1,
                cand_max_level=2,
            )
            st = m.forward_image_adaptive(images)
            assert torch.isfinite(st.logits).all()


def test_cuj4_entmax_splitter_closes_loop() -> None:
    torch.manual_seed(0)
    model = _small_model(splitter_type="entmax", depth=1, use_value_ste_gate=False)
    r12 = R12AuxLoss(min_level=1, prior_type="uniform")
    optimizer = torch.optim.AdamW(build_param_groups(model, weight_decay=0.01), lr=1e-3)
    images = torch.randn(2, 3, 32, 32)
    targets = torch.tensor([0, 2], dtype=torch.long)
    metrics = train_step(model, optimizer, images, targets, aux_loss=r12)
    assert not metrics["skipped"]
    assert metrics["loss"] == metrics["loss"]  # finite


def test_cuj4_padding_perturbation_zero_with_pattern_plugin() -> None:
    torch.manual_seed(0)
    model = FractalCurveViT(
        dim=16,
        heads=1,
        dim_head=16,
        num_classes=3,
        depth=2,
        max_level=2,
        use_lca_bias=True,
        use_pattern_plugin=True,
    ).eval()
    tokens = torch.randn(2, 5, 16)
    data = torch.tensor(
        [
            [[0, 0, 0], [0, 0, 1], [1, 0, 1], [0, 0, -1], [0, 0, -1]],
            [[0, 0, 0], [1, 1, 2], [0, 1, 2], [1, 0, 1], [0, 0, -1]],
        ],
        dtype=torch.long,
    )
    levels = LevelsInfo(data, max_level=2)
    mask = attention_mask_from_depths(levels.depths)

    poisoned = tokens.clone()
    poisoned[0, 3:] = 1e4
    poisoned[1, 4:] = -1e4

    with torch.no_grad():
        clean = model(tokens, levels, mask).logits
        dirty = model(poisoned, levels, mask).logits
    assert (clean - dirty).abs().max().item() == 0.0
