"""端到端训练闭环与消融契约验收测试（CUJ 1 / CUJ 2 / CUJ 4）。"""

from __future__ import annotations

import pytest
import torch

from fractal_curve_vit import (
    FractalCurveViT,
    FractalViTConfig,
    fractal_vit_config,
    vit_baseline_config,
)
from fractal_curve_vit.core.constants import MAX_LEVEL_CAPACITY
from fractal_curve_vit.core.levels_info import LevelsInfo
from fractal_curve_vit.core.measure_auxiliary_loss import R12AuxLoss
from fractal_curve_vit.models.manifold_attention import attention_mask_from_depths
from fractal_curve_vit.training import build_param_groups, fractal_grad_scaler, train_step
from fractal_curve_vit.utils.nan_guard import NaNGuard


def _small_model(**overrides) -> FractalCurveViT:
    defaults = dict(
        dim=32,
        heads=1,
        dim_head=32,
        override_mlp_dim=64,
        num_classes=4,
        depth=2,
        channels=3,
        base_patch_size=4,
        conv_layers=2,
        use_batch_norm=False,
        splitter_type="h1ss",
        override_cand_max_level=2,
        override_num_tokens_k=8,
        use_lca_bias=True,
        use_pattern_plugin=True,
        use_value_ste_gate=True,
        use_final_norm=True,
        use_embed_rope=False,
        enable_nan_grad_hooks=False,
    )
    defaults.update(overrides)
    return FractalCurveViT(FractalViTConfig(**defaults))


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
    no_decay_ids = {id(p) for p in groups[1]["params"]}
    assert id(model.cls_token) in no_decay_ids
    assert id(model.candidate_splitter.smoother.conv.weight) in no_decay_ids

    optimizer = torch.optim.AdamW(groups, lr=5e-3)
    images = torch.randn(4, 3, 32, 32)
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    seen_nonzero: dict[str, bool] = {
        name: False for name, p in model.named_parameters() if p.requires_grad
    }
    first_step_all_present = True
    metrics: dict[str, float | bool] = {}

    for step in range(80):
        metrics = train_step(
            model, optimizer, images, targets, aux_loss=r12, progress=min(step / 80.0, 1.0)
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
    handle = model.head.weight.register_hook(lambda g: torch.full_like(g, float("inf")))
    try:
        images = torch.randn(2, 3, 32, 32)
        targets = torch.tensor([0, 1], dtype=torch.long)
        metrics = train_step(
            model, optimizer, images, targets, scaler=scaler, nan_guard=guard
        )
    finally:
        handle.remove()

    assert metrics["skipped"] is True
    assert guard.issue_count >= 1
    torch.testing.assert_close(model.head.weight.detach(), weight_before)
    assert scaler.get_scale() == 1024.0


def test_cuj4_configs_and_ablation_switches() -> None:
    base_cfg = vit_baseline_config(
        dim=32,
        heads=1,
        dim_head=32,
        num_classes=4,
        depth=1,
        use_batch_norm=False,
        override_uniform_grid_level=2,
    )
    frac_cfg = fractal_vit_config(
        dim=32,
        heads=1,
        dim_head=32,
        num_classes=4,
        depth=1,
        use_batch_norm=False,
        override_cand_max_level=2,
        override_num_tokens_k=8,
    )
    base_model = FractalCurveViT(base_cfg)
    frac_model = FractalCurveViT(frac_cfg)
    images = torch.randn(2, 3, 32, 32)

    out_base = base_model.forward_image_adaptive(images)
    out_frac = frac_model.forward_image_adaptive(images)
    assert out_base.logits.shape == (2, 4)
    assert out_frac.logits.shape == (2, 4)
    assert torch.equal(out_base.num_tokens, torch.tensor([16, 16]))
    assert torch.equal(out_frac.num_tokens, torch.tensor([8, 8]))

    for rope_mode in ("dual", "axial_2d", "fractal", "none"):
        m = _small_model(rope_mode=rope_mode, depth=1)
        st = m.forward_image_adaptive(images)
        assert torch.isfinite(st.logits).all()

    for dh in (32, 64):
        m = _small_model(
            dim=dh,
            heads=1,
            dim_head=dh,
            rope_mode="fractal",
            depth=1,
            override_cand_max_level=2,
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
    assert metrics["loss"] == metrics["loss"]


def test_cuj4_padding_perturbation_zero_with_pattern_plugin() -> None:
    torch.manual_seed(0)
    model = FractalCurveViT(
        FractalViTConfig(
            dim=32,
            heads=1,
            dim_head=32,
            num_classes=3,
            depth=2,
            use_lca_bias=True,
            use_pattern_plugin=True,
        )
    ).eval()
    tokens = torch.randn(2, 5, 32)
    lv = MAX_LEVEL_CAPACITY
    data = torch.zeros((2, 5, lv + 1), dtype=torch.long)
    data[0, :, -1] = torch.tensor([0, 1, 1, -1, -1])
    data[1, :, -1] = torch.tensor([0, 2, 2, 1, -1])
    data[1, 1, 0:2] = torch.tensor([1, 1])
    data[1, 2, 0:2] = torch.tensor([0, 1])
    data[1, 3, 0] = 1
    levels = LevelsInfo(data, max_level=lv)
    mask = attention_mask_from_depths(levels.depths)

    poisoned = tokens.clone()
    poisoned[0, 3:] = 1e4
    poisoned[1, 4:] = -1e4

    with torch.no_grad():
        clean = model(tokens, levels, mask).logits
        dirty = model(poisoned, levels, mask).logits
    assert (clean - dirty).abs().max().item() == 0.0


def test_compile_temperature_annealing_zero_recompiles() -> None:
    torch.manual_seed(0)
    model = _small_model(depth=1, override_cand_max_level=4, override_num_tokens_k=None).train()
    images = torch.randn(2, 3, 64, 64)
    targets = torch.tensor([0, 1], dtype=torch.long)
    optimizer = torch.optim.AdamW(build_param_groups(model, weight_decay=0.01), lr=1e-3)

    torch._dynamo.reset()
    compiled = torch.compile(model, backend="eager")

    # Step 0 triggers initial compilation; t=1..20 must reuse the compiled frame with 0 recompiles
    train_step(compiled, optimizer, images, targets, progress=0.0)
    frames_after_warmup = torch._dynamo.utils.counters["frames"]["ok"]
    for step in range(1, 20):
        metrics = train_step(compiled, optimizer, images, targets, progress=step / 20.0)
        assert not metrics["skipped"]
    frames_after_20 = torch._dynamo.utils.counters["frames"]["ok"]
    assert frames_after_20 == frames_after_warmup


def test_forward_dispatch_eval_scheduler_checkpoint_and_guards(tmp_path) -> None:
    from fractal_curve_vit.training import (
        build_warmup_cosine_scheduler,
        eval_step,
        load_checkpoint,
        save_checkpoint,
    )

    torch.manual_seed(0)
    model = _small_model(depth=1).train()
    images = torch.randn(2, 3, 32, 32)
    targets = torch.tensor([0, 3], dtype=torch.long)

    # 4D dispatch rejects levels_info; 3D dispatch requires levels_info
    with pytest.raises(ValueError, match="levels_info"):
        model(images, levels_info=object())
    with pytest.raises(ValueError, match="levels_info"):
        model(torch.randn(2, 5, 32))

    # eval_step restores training flag and computes non-empty depth_distribution for all 3 splitters
    for stype in ("h1ss", "entmax", "uniform"):
        cfg = (
            vit_baseline_config(
                dim=32,
                heads=1,
                dim_head=32,
                num_classes=4,
                depth=1,
                use_batch_norm=False,
                override_uniform_grid_level=3,
            )
            if stype == "uniform"
            else FractalViTConfig(
                dim=32, heads=1, dim_head=32, num_classes=4, depth=1, splitter_type=stype
            )
        )
        m = FractalCurveViT(cfg).train()
        ev = eval_step(m, images, targets)
        assert m.training is True
        assert 0.0 <= ev["top1"] <= 1.0
        assert 0.0 <= ev["top5"] <= 1.0
        assert len(ev["depth_distribution"]) >= 1
        assert abs(sum(ev["depth_distribution"].values()) - 1.0) < 1e-4

    # Scheduler warmup & cosine bounds
    optimizer = torch.optim.AdamW(build_param_groups(model, weight_decay=0.05), lr=1e-2)
    sched = build_warmup_cosine_scheduler(optimizer, total_steps=10, warmup_steps=2, min_lr_ratio=0.1)
    lrs = []
    for _ in range(12):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        sched.step()
    assert lrs[0] == pytest.approx(5e-3)
    assert lrs[1] == pytest.approx(1e-2)
    assert lrs[-1] == pytest.approx(1e-3)

    # Checkpoint round-trip with weights_only=True preserves annealed temperature & exact logits
    model.candidate_splitter.set_temperature(0.42)
    ckpt = tmp_path / "ckpt.pt"
    save_checkpoint(ckpt, model, optimizer, scheduler=sched, epoch=3, step=12, extra={"tag": "t"})
    reloaded = _small_model(depth=1).eval()
    meta = load_checkpoint(ckpt, reloaded, optimizer, scheduler=sched, map_location="cpu")
    assert meta["epoch"] == 3 and meta["step"] == 12 and meta["extra"] == {"tag": "t"}
    assert meta["config"]["dim"] == 32
    torch.testing.assert_close(reloaded.candidate_splitter.temperature, torch.tensor(0.42))
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(images).logits, reloaded(images).logits)

    # enable_nan_grad_hooks=True + NaNGuard raises ValueError
    hook_model = _small_model(depth=1, enable_nan_grad_hooks=True)
    hook_opt = torch.optim.AdamW(build_param_groups(hook_model), lr=1e-3)
    with pytest.raises(ValueError, match="enable_nan_grad_hooks"):
        train_step(hook_model, hook_opt, images, targets, nan_guard=NaNGuard())

    # uniform default grid_level=4 on 32x32 raises ValueError
    uni_default = FractalCurveViT(
        vit_baseline_config(dim=32, heads=1, dim_head=32, num_classes=4, depth=1)
    )
    with pytest.raises(ValueError, match="uniform_grid_level"):
        uni_default(images)


@pytest.mark.parametrize(
    "stype,size,extra",
    [
        ("h1ss", 32, {}),
        ("h1ss", 224, {}),
        ("entmax", 32, {}),
        ("entmax", 224, {}),
        ("uniform", 32, {"override_uniform_grid_level": 3}),
        ("uniform", 224, {}),
    ],
)
def test_all_splitters_zero_dead_parameters(stype: str, size: int, extra: dict) -> None:
    torch.manual_seed(0)
    cfg = FractalViTConfig(
        dim=64,
        heads=2,
        dim_head=32,
        num_classes=4,
        depth=2,
        splitter_type=stype,
        use_batch_norm=True,
        **extra,
    )
    model = FractalCurveViT(cfg).train()
    images = torch.randn(2, 3, size, size)
    targets = torch.tensor([0, 2], dtype=torch.long)
    stats = model(images)
    loss = torch.nn.functional.cross_entropy(stats.logits, targets)
    loss.backward()
    dead = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or p.grad.abs().max().item() == 0.0)
    ]
    if stype == "entmax" and size == 224 and stats.selected_depths is not None:
        # 仅当单步随机初始化全部选中 depth==4 时允许 fpn_conv.1 本步未被路由
        if bool((stats.selected_depths == 4).all().item()):
            dead = [n for n in dead if not n.startswith("patch_embed.fpn_conv.1.")]
    assert dead == [], f"{stype} {size}x{size} dead params: {dead}"
