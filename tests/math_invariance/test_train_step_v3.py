"""整模型训练步：forward_image → CrossEntropy → backward 梯度有限。

文档 §2.2 要求 logits 为 FP32 供 CrossEntropy 稳定。§5.1 的梯度钳制保证
反向不产生 NaN/Inf。这是把 SharedConv、FPN、ROI、RoPE、SDPA、残差门、
分类头串起来后的端到端不变量。
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed


class _Token:
    def __init__(self, depth: int, index: int) -> None:
        self.depth = depth
        self.region = SimpleNamespace(x1=index * 4, y1=0, x2=index * 4 + 4, y2=4)


def _splits() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(num_tokens=2, tokens=[_Token(2, 0), _Token(3, 1)]),
        SimpleNamespace(num_tokens=1, tokens=[_Token(4, 0)]),
    ]


def test_full_train_step_produces_finite_gradients() -> None:
    torch.manual_seed(0)
    embed = HilbertNativePatchEmbed(
        channels=3, dim=32, base_patch_size=4, max_level=4,
        conv_layers=1, use_batch_norm=False,
    )
    model = FractalCurveViT(
        dim=32, heads=1, dim_head=32, num_classes=3, depth=2,
        max_level=4, patch_embed=embed,
    )
    model.train()
    images = torch.randn(2, 3, 16, 16)
    stats = model.forward_image(images, _splits())

    assert stats.logits.dtype == torch.float32
    assert stats.logits.shape == (2, 3)
    targets = torch.tensor([0, 2])
    loss = F.cross_entropy(stats.logits, targets)
    assert torch.isfinite(loss)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no gradients were produced"
    for grad in grads:
        assert torch.isfinite(grad).all()


def test_logits_stay_within_clamp_times_alpha() -> None:
    torch.manual_seed(1)
    embed = HilbertNativePatchEmbed(
        channels=3, dim=32, base_patch_size=4, max_level=4,
        conv_layers=1, use_batch_norm=False,
    )
    model = FractalCurveViT(
        dim=32, heads=1, dim_head=32, num_classes=3, depth=1,
        max_level=4, patch_embed=embed,
    )
    model.eval()
    with torch.no_grad():
        model.alpha_modulator.logit_scale = 2.0
        stats = model.forward_image(torch.randn(2, 3, 16, 16), _splits())
    # clamp 在 alpha 之前：|logits| <= 10 * |alpha|
    assert stats.logits.abs().max().item() <= 10.0 * 2.0 + 1e-4
