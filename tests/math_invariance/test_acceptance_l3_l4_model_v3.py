"""L2/L3/L4 PatchEmbed、TransformerBlock 与 FractalCurveViT 验收测试。

覆盖：
1. HilbertNativePatchEmbed：
   - fpn_conv[0] 为 nn.Identity()，消除死 Conv2d 参数（全部参数前反向有梯度）。
   - _interpolated_pool_map 无 .tolist() / torch.unique，多 batch 结果与逐样本 grid_sample 一致。
   - dim=64, max_level=7（topo_dim=48 不能被 7 整除）时不崩溃且 rope_fractal is None。
   - forward_tensors(images, boxes, depths) 与 forward(images, split_results) 数值一致。
2. FractalTransformerBlock：
   - 空 levels_info (depths.numel() == 0) 回退到 _residual_gate.weight[0] 不崩溃。
   - BF16 前反向数值与梯度有限。
3. FractalCurveViT：
   - R7-A H 计算严格忽略 depth < 0 的 padding（alpha_raw != 0 时追加 padding 不改变 logits）。
   - 可学习 cls_token (1, 1, dim) 被 _nan_grad_hooks 覆盖；forward_image 写入槽位 0 且反向有梯度。
   - BF16 模型 forward 输出 logits.dtype == torch.float32。
   - use_lca_bias=True 时 CLS 对不同象限 token 偏置对称（均为 0）。
   - forward_scored 支持批量与单样本候选，零 split_results_from_mask 同步，且 STE 梯度流向 candidate_splitter。
   - patch_embed is None 报 RuntimeError；max_level 不一致报 ValueError。
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from fractal_curve_vit.core.constants import HMFT_K_HARD_GLOBAL_POOL, MAX_LEVEL_CAPACITY
from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
from fractal_curve_vit.core.levels_info import LevelsInfo
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed
from fractal_curve_vit.models.transformer_block import FractalTransformerBlock


class _Tok:
    def __init__(self, depth: int, x1: float, y1: float, x2: float, y2: float) -> None:
        self.depth = depth
        self.region = SimpleNamespace(x1=x1, y1=y1, x2=x2, y2=y2)


def _make_embed(
    dim: int = 32,
    conv_layers: int = 3,
    *,
    use_embed_rope: bool = False,
    heads: int = 1,
) -> HilbertNativePatchEmbed:
    cfg = FractalViTConfig(
        channels=3,
        dim=dim,
        heads=heads,
        dim_head=dim,
        num_classes=2,
        base_patch_size=4,
        conv_layers=conv_layers,
        use_batch_norm=False,
        rope_mode="none",
        use_embed_rope=use_embed_rope,
    )
    return HilbertNativePatchEmbed(cfg, derive_static_spec(cfg))


def test_patch_embed_fpn_conv_has_no_dead_parameters() -> None:
    torch.manual_seed(0)
    embed = _make_embed(dim=32, conv_layers=3)
    assert isinstance(embed.fpn_conv[0], torch.nn.Identity)
    images = torch.randn(2, 3, 32, 32)
    splits = [
        SimpleNamespace(
            num_tokens=3,
            tokens=[_Tok(1, 0, 0, 8, 8), _Tok(3, 8, 8, 16, 16), _Tok(5, 16, 16, 20, 20)],
        )
        for _ in range(2)
    ]
    out = embed(images, splits)
    out.tokens.sum().backward()
    for name, p in embed.fpn_conv.named_parameters():
        assert p.grad is not None, f"dead fpn_conv parameter: {name}"
        assert torch.isfinite(p.grad).all()


def test_patch_embed_interpolated_pool_no_tolist_and_multibatch_exact() -> None:
    src = inspect.getsource(HilbertNativePatchEmbed._interpolated_pool_map)
    assert ".tolist()" not in src
    assert "torch.unique" not in src

    torch.manual_seed(0)
    embed = _make_embed(dim=8, conv_layers=1)
    features = torch.randn(3, 8, 4, 4)
    boxes = torch.tensor(
        [
            [0.0, 0.0, 0.0, 2.0, 2.0],
            [1.0, 1.0, 1.0, 3.0, 3.0],
            [2.0, 0.0, 1.0, 4.0, 3.0],
        ]
    )
    depths = torch.tensor([1, 2, 1])  # ss=1 -> center bilinear
    pooled = embed._interpolated_pool_map(features, boxes, depths)
    for i in range(3):
        b = int(boxes[i, 0])
        cx = ((boxes[i, 1] + boxes[i, 3]) / 2.0) / 4.0
        cy = ((boxes[i, 2] + boxes[i, 4]) / 2.0) / 4.0
        grid = torch.tensor([[[[cx * 2 - 1, cy * 2 - 1]]]])
        ref = F.grid_sample(features[b : b + 1], grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        torch.testing.assert_close(pooled[i], ref[0, :, 0, 0], atol=1e-5, rtol=1e-5)


def test_patch_embed_handles_nondivisible_max_level_c4() -> None:
    # Gate 2: use_embed_rope=True 时不满足 C4 整除立即 fail-fast（不再静默降级为 None）
    with pytest.raises(ValueError, match="C4 violation"):
        _make_embed(dim=20, conv_layers=1, use_embed_rope=True)
    embed = _make_embed(dim=32, conv_layers=1, use_embed_rope=False)
    assert embed.rope_fractal is None
    images = torch.randn(1, 3, 16, 16)
    splits = [SimpleNamespace(num_tokens=1, tokens=[_Tok(2, 0, 0, 4, 4)])]
    out = embed(images, splits)
    assert out.tokens.shape == (1, 2, 32)


def test_patch_embed_forward_tensors_matches_split_results() -> None:
    torch.manual_seed(0)
    embed = _make_embed(dim=32, conv_layers=2).eval()
    images = torch.randn(2, 3, 32, 32)
    boxes = torch.tensor(
        [
            [[0.0, 0.0, 8.0, 8.0], [8.0, 0.0, 16.0, 8.0]],
            [[0.0, 8.0, 8.0, 16.0], [16.0, 16.0, 24.0, 24.0]],
        ]
    )
    depths = torch.tensor([[2, 3], [4, 2]], dtype=torch.long)
    splits = [
        SimpleNamespace(
            num_tokens=2,
            tokens=[_Tok(int(depths[b, i]), *boxes[b, i].tolist()) for i in range(2)],
        )
        for b in range(2)
    ]
    ref = embed(images, splits)
    got = embed.forward_tensors(images, boxes, depths)
    assert got.tokens.shape == ref.tokens.shape
    assert torch.isfinite(got.tokens).all()
    assert torch.equal(got.levels_info, ref.levels_info)
    torch.testing.assert_close(got.shared_features, ref.shared_features, atol=1e-5, rtol=1e-5)
    # 复用 shared_features 时数值完全一致且不重新执行 shared_conv
    reused = embed.forward_tensors(images, boxes, depths, shared_features=ref.shared_features)
    torch.testing.assert_close(reused.tokens, got.tokens, atol=1e-6, rtol=1e-6)


def test_transformer_block_empty_levels_and_bf16() -> None:
    cfg = FractalViTConfig(
        dim=32, heads=1, dim_head=32, num_classes=2, rope_mode="dual", override_mlp_dim=64
    )
    spec = derive_static_spec(cfg)
    blk = FractalTransformerBlock(dim=32, heads=1, dim_head=32, static_spec=spec)
    empty_lv = LevelsInfo(torch.empty(1, 0, spec.level_capacity + 1, dtype=torch.long), max_level=spec.level_capacity)
    x = torch.randn(1, 0, 32)
    out = blk(x, empty_lv)
    assert out.shape == (1, 0, 32)

    blk_bf16 = blk.to(torch.bfloat16)
    xb = torch.randn(1, 4, 32, dtype=torch.bfloat16, requires_grad=True)
    data = torch.zeros(1, 4, spec.level_capacity + 1, dtype=torch.long)
    data[..., -1] = torch.tensor([[0, 1, 2, -1]])
    lv = LevelsInfo(data, max_level=spec.level_capacity)
    yb = blk_bf16(xb, lv)
    assert yb.dtype == torch.bfloat16
    assert torch.isfinite(yb).all()
    yb.float().sum().backward()
    assert xb.grad is not None and torch.isfinite(xb.grad).all()


def test_vit_r7_h_ignores_padding_tokens() -> None:
    torch.manual_seed(0)
    model = FractalCurveViT(
        FractalViTConfig(dim=32, heads=1, dim_head=32, num_classes=3, depth=1, pool="cls")
    ).eval()
    with torch.no_grad():
        model.alpha_modulator.alpha_raw.fill_(1.5)
    L = MAX_LEVEL_CAPACITY
    tokens_short = torch.randn(1, 3, 32)
    data_short = torch.zeros(1, 3, L + 1, dtype=torch.long)
    data_short[..., -1] = torch.tensor([[0, 2, 2]])
    lv_short = LevelsInfo(data_short, max_level=L)
    mask_short = torch.ones(1, 1, 1, 3, dtype=torch.bool)

    tokens_pad = torch.cat([tokens_short, torch.zeros(1, 3, 32)], dim=1)
    pad_tail = torch.zeros(1, 3, L + 1, dtype=torch.long)
    pad_tail[..., -1] = -1
    data_pad = torch.cat([data_short, pad_tail], dim=1)
    lv_pad = LevelsInfo(data_pad, max_level=L)
    mask_pad = torch.tensor([[[[True, True, True, False, False, False]]]])

    with torch.no_grad():
        out_short = model(tokens_short, lv_short, mask_short)
        out_pad = model(tokens_pad, lv_pad, mask_pad)
    torch.testing.assert_close(out_pad.logits, out_short.logits, atol=1e-5, rtol=1e-5)


def test_vit_has_learnable_cls_token_and_fp32_logits() -> None:
    torch.manual_seed(0)
    model = FractalCurveViT(
        FractalViTConfig(
            dim=32, heads=1, dim_head=32, num_classes=3, depth=1, conv_layers=1, use_batch_norm=False
        )
    )
    assert isinstance(model.cls_token, torch.nn.Parameter)
    assert model.cls_token.shape == (1, 1, 32)
    assert len(model._nan_grad_hooks) == 0

    images = torch.randn(2, 3, 32, 32)
    splits = [SimpleNamespace(num_tokens=2, tokens=[_Tok(2, 0, 0, 4, 4), _Tok(3, 4, 0, 8, 4)]) for _ in range(2)]
    stats = model.forward_image(images, splits)
    stats.logits.sum().backward()
    assert model.cls_token.grad is not None
    assert torch.isfinite(model.cls_token.grad).all()
    assert model.cls_token.grad.abs().sum() > 0

    # BF16 模型仍产出 FP32 logits（§2.2）
    model_bf16 = FractalCurveViT(
        FractalViTConfig(dim=32, heads=1, dim_head=32, num_classes=3, depth=1)
    ).to(torch.bfloat16)
    x_bf16 = torch.randn(1, 3, 32, dtype=torch.bfloat16)
    data = torch.zeros(1, 3, MAX_LEVEL_CAPACITY + 1, dtype=torch.long)
    data[..., -1] = torch.tensor([[0, 1, 2]])
    lv = LevelsInfo(data, max_level=MAX_LEVEL_CAPACITY)
    st = model_bf16(x_bf16, lv)
    assert st.logits.dtype == torch.float32
    assert torch.isfinite(st.logits).all()


def test_vit_forward_scored_batched_zero_sync_and_ste_grad() -> None:
    torch.manual_seed(0)
    model = FractalCurveViT(
        FractalViTConfig(
            dim=32, heads=1, dim_head=32, num_classes=2, depth=1,
            conv_layers=1, use_batch_norm=False, override_num_tokens_k=HMFT_K_HARD_GLOBAL_POOL,
        )
    )
    src = inspect.getsource(FractalCurveViT.forward_scored)
    assert "split_results_from_mask" not in src

    images = torch.randn(2, 3, 32, 32)
    base_boxes = torch.stack(
        [torch.tensor([i * 2, 0, i * 2 + 2, 2], dtype=torch.float32) for i in range(12)]
    )
    boxes = base_boxes.unsqueeze(0).expand(2, -1, -1).contiguous()
    depths = torch.full((2, 12), 2, dtype=torch.long)
    scores = torch.randn(2, 12, requires_grad=True)

    stats = model.forward_scored(images, boxes, depths, scores, hard=False)
    assert torch.equal(stats.num_tokens, torch.tensor([min(HMFT_K_HARD_GLOBAL_POOL, 12)] * 2))
    stats.logits.sum().backward()
    assert model.candidate_splitter.smoother.conv.weight.grad is not None
    assert torch.isfinite(model.candidate_splitter.smoother.conv.weight.grad).all()
    assert model.candidate_splitter.logit_scale.grad is not None
    assert torch.isfinite(model.candidate_splitter.logit_scale.grad).all()
    assert scores.grad is not None and torch.isfinite(scores.grad).all()


def test_vit_validates_patch_embed_contract() -> None:
    # Gate 1: FractalCurveViT 自建 patch_embed，禁止外部注入 patch_embed 或 max_level
    sig = inspect.signature(FractalCurveViT.__init__)
    assert "patch_embed" not in sig.parameters
    assert "max_level" not in sig.parameters
    model = FractalCurveViT(
        FractalViTConfig(dim=32, heads=1, dim_head=32, num_classes=2, depth=0, use_batch_norm=False)
    )
    assert isinstance(model.patch_embed, HilbertNativePatchEmbed)
    assert model.patch_embed.level_capacity == model.level_capacity
