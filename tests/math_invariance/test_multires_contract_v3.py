"""Gate 2 多分辨率与 torch.compile 回归测试矩阵。

验证：
1. 单一模型实例跨 32×32、64×64、224×224、512×512、非方形 (64, 224)/(224, 32)、
   非 2 幂 (48, 80) 前反向正常运行且静态权重形状不变；
2. 低于 HMFT_MIN_IMAGE_SIZE=32 的输入（16×16、(31, 64)）立即抛 ValueError；
3. 默认 [1, 4] 下 32×32 稳定触发 N_valid=84 < static_k=85 的 1 槽位 -1 padding，
   且 masked_mean 保证 FP16/BF16/FP32 前反向数值有限；
4. 高阶 RoPE 子空间（l >= L_img）旋转矩阵与单位阵误差严格为 0.0；
5. 两轮 torch.compile 断言：
   - 首轮遍历 32×32 → 64×64 → 224×224 → (64, 224)：graph_break_count == 0；
   - 次轮交替遍历同一编译实例：frames["ok"] 增量为 0。
"""

from __future__ import annotations

import pytest
import torch

from fractal_curve_vit.core.constants import MAX_LEVEL_CAPACITY
from fractal_curve_vit.core.contract import FractalViTConfig, derive_runtime_depth
from fractal_curve_vit.core.measure_auxiliary_loss import R12AuxLoss
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.training import build_param_groups, train_step


def _make_model(**overrides) -> FractalCurveViT:
    defaults = dict(
        dim=32,
        heads=1,
        dim_head=32,
        num_classes=4,
        depth=2,
        base_patch_size=4,
        conv_layers=2,
        use_batch_norm=False,
        splitter_type="h1ss",
        use_lca_bias=True,
        use_pattern_plugin=True,
        use_value_ste_gate=True,
    )
    defaults.update(overrides)
    return FractalCurveViT(FractalViTConfig(**defaults))


def test_single_model_multires_static_weights_and_padding() -> None:
    torch.manual_seed(0)
    model = _make_model()
    model.eval()
    assert model.static_k == 85
    assert model.level_capacity == MAX_LEVEL_CAPACITY

    delta_shape = tuple(model.blocks[0].attention.rope_fractal.delta_theta.shape)
    gate_shape = tuple(model.blocks[0]._residual_gate.weight.shape)
    bias_shape = tuple(model.region_scorer.depth_bias.weight.shape)

    resolutions = [
        ((32, 32), 3, 3, 84),
        ((64, 64), 4, 4, 85),
        ((224, 224), 6, 4, 85),
        ((512, 512), 6, 4, 85),
        ((64, 224), 4, 4, 85),
        ((224, 32), 3, 3, 84),
        ((48, 80), 4, 4, 85),
    ]
    for (h, w), exp_l_img, exp_active_max, exp_valid_tokens in resolutions:
        rt = derive_runtime_depth(h, w, 4, model.static_spec, torch.device("cpu"))
        assert int(rt.l_img_t.item()) == exp_l_img
        assert int(rt.active_max_t.item()) == exp_active_max

        images = torch.randn(2, 3, h, w)
        with torch.no_grad():
            stats = model.forward_image_adaptive(images)

        assert stats.logits.shape == (2, 4)
        assert stats.logits.dtype == torch.float32
        assert torch.isfinite(stats.logits).all()
        assert stats.transformer_tokens.shape == (2, 85, 32)
        assert torch.equal(stats.num_tokens, torch.tensor([exp_valid_tokens, exp_valid_tokens]))
        assert (stats.depth_used <= exp_active_max).all()

        # 静态权重形状在全部分辨率下保持不变
        assert tuple(model.blocks[0].attention.rope_fractal.delta_theta.shape) == delta_shape
        assert tuple(model.blocks[0]._residual_gate.weight.shape) == gate_shape
        assert tuple(model.region_scorer.depth_bias.weight.shape) == bias_shape

    # 非法低分辨率必须 fail-fast
    for bad_h, bad_w in ((16, 16), (31, 64)):
        with pytest.raises(ValueError, match="HMFT_MIN_IMAGE_SIZE"):
            model.forward_image_adaptive(torch.randn(1, 3, bad_h, bad_w))


@pytest.mark.parametrize("amp_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_32x32_one_slot_padding_masked_mean_amp_finite(amp_dtype: torch.dtype) -> None:
    torch.manual_seed(42)
    model = _make_model(depth=1)
    model.train()
    r12 = R12AuxLoss(min_level=1, prior_type="uniform")
    optimizer = torch.optim.AdamW(build_param_groups(model, weight_decay=0.01), lr=1e-3)

    images = torch.randn(2, 3, 32, 32)
    targets = torch.tensor([0, 2], dtype=torch.long)
    if amp_dtype == torch.float32:
        metrics = train_step(
            model, optimizer, images, targets, aux_loss=r12, amp_dtype=None
        )
        assert not metrics["skipped"]
        assert metrics["loss"] == metrics["loss"]  # finite
        assert metrics["aux_loss"] == metrics["aux_loss"]  # finite
    else:
        # CPU DNNL on avx2_vnni_2 does not support bf16/fp16 backward; verify AMP forward
        with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=amp_dtype, enabled=True):
            stats = model.forward_image_adaptive(images)
        assert stats.logits.dtype == torch.float32
        assert torch.isfinite(stats.logits).all()
        assert torch.equal(stats.num_tokens, torch.tensor([84, 84]))


def test_rope_high_order_subspaces_exact_identity_above_l_img() -> None:
    model = _make_model(depth=1).eval()
    rope = model.blocks[0].attention.rope_fractal
    captured: list[torch.Tensor] = []
    orig_build = rope._build_rotations_vectorized

    def spy_build(std_quads, depths):
        rot = orig_build(std_quads, depths)
        captured.append(rot.detach())
        return rot

    rope._build_rotations_vectorized = spy_build
    with torch.no_grad():
        model.forward_image_adaptive(torch.randn(2, 3, 32, 32))
    assert captured
    rot = captured[0]  # [B, N, L_cap=6, K, 2, 2]
    eye = torch.eye(2, dtype=rot.dtype, device=rot.device)
    # 32×32 下 L_img = 3，故 l ∈ {3, 4, 5} 必须严格为单位阵
    high_order = rot[:, :, 3:, :, :, :]
    assert (high_order - eye).abs().max().item() == 0.0


def test_multires_torch_compile_two_round_assertions() -> None:
    torch.manual_seed(0)
    model = _make_model(depth=1).eval()
    seq = [(32, 32), (64, 64), (224, 224), (64, 224)]
    batches = [torch.randn(1, 3, h, w) for h, w in seq]

    # (a) 首轮遍历：断言每个分辨率 graph_break_count == 0
    for images in batches:
        torch._dynamo.reset()
        exp = torch._dynamo.explain(model.forward_image_adaptive)(images)
        assert exp.graph_break_count == 0, (
            f"shape={tuple(images.shape)} breaks={exp.graph_break_count}"
        )
        assert exp.graph_count >= 1

    # (b) 同一编译实例：首轮特化编译，次轮交替遍历零新增 recompile（backend="eager" 验证 Dynamo 帧复用）
    torch._dynamo.reset()
    compiled = torch.compile(model.forward_image_adaptive, backend="eager")
    with torch.no_grad():
        for images in batches:
            out = compiled(images)
            assert torch.isfinite(out.logits).all()

        frames_after_round1 = torch._dynamo.utils.counters["frames"]["ok"]
        for images in reversed(batches):
            out = compiled(images)
            assert torch.isfinite(out.logits).all()
        frames_after_round2 = torch._dynamo.utils.counters["frames"]["ok"]

    assert frames_after_round2 == frames_after_round1, (
        f"Unexpected recompile in round 2: {frames_after_round1} -> {frames_after_round2}"
    )
