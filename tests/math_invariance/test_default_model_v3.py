"""文档默认配置：12 层 transformer，完整图像前向可用。

INVARIANTS §1.1：FractalCurveViT 是 12 层 Transformer。
默认 depth=12 的模型经 forward_image 产出正确形状，CrossEntropy 与梯度有限。
shared_features 形状 [B, dim, H/p, W/p]（§2.3）。
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from fractal_curve_vit import FractalCurveViT
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed


class _Tok:
    def __init__(self, depth: int, index: int) -> None:
        self.depth = depth
        self.region = SimpleNamespace(x1=index * 4, y1=0, x2=index * 4 + 4, y2=4)


def test_default_depth_is_twelve_layers() -> None:
    model = FractalCurveViT(dim=64, heads=4, dim_head=32, num_classes=10, max_level=4)
    assert model.depth == 12
    assert len(model.blocks) == 12


def test_default_model_full_image_forward_and_backward() -> None:
    torch.manual_seed(0)
    embed = HilbertNativePatchEmbed(
        channels=3, dim=64, base_patch_size=4, max_level=4, conv_layers=2
    )
    model = FractalCurveViT(
        dim=64, heads=4, dim_head=32, num_classes=10, max_level=4, patch_embed=embed
    )
    model.train()
    splits = [
        SimpleNamespace(num_tokens=3, tokens=[_Tok(2, 0), _Tok(3, 1), _Tok(4, 2)])
        for _ in range(2)
    ]
    images = torch.randn(2, 3, 32, 32)
    stats = model.forward_image(images, splits)

    assert stats.logits.shape == (2, 10)
    assert torch.equal(stats.num_tokens, torch.tensor([3, 3]))  # 排除 CLS，仅计有效 patch
    assert torch.equal(stats.depth_used, torch.tensor([4, 4]))
    assert stats.shared_features.shape == (2, 64, 8, 8)  # H/p = 32/4

    loss = F.cross_entropy(stats.logits, torch.tensor([0, 1]))
    assert torch.isfinite(loss)
    loss.backward()
    for param in model.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()
