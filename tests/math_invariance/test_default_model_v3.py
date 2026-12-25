"""文档默认配置：12 层 transformer，完整图像前向可用。"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from fractal_curve_vit import FractalCurveViT, FractalViTConfig


class _Tok:
    def __init__(self, depth: int, index: int) -> None:
        self.depth = depth
        self.region = SimpleNamespace(x1=index * 4, y1=0, x2=index * 4 + 4, y2=4)


def test_default_depth_is_twelve_layers() -> None:
    model = FractalCurveViT(FractalViTConfig(dim=64, heads=4, dim_head=32, num_classes=10))
    assert model.depth == 12
    assert len(model.blocks) == 12


def test_default_model_full_image_forward_and_backward() -> None:
    torch.manual_seed(0)
    model = FractalCurveViT(FractalViTConfig(dim=64, heads=4, dim_head=32, num_classes=10))
    model.train()
    splits = [
        SimpleNamespace(num_tokens=3, tokens=[_Tok(2, 0), _Tok(3, 1), _Tok(4, 2)])
        for _ in range(2)
    ]
    images = torch.randn(2, 3, 32, 32)
    stats = model.forward_image(images, splits)

    assert stats.logits.shape == (2, 10)
    assert torch.equal(stats.num_tokens, torch.tensor([3, 3]))
    assert torch.equal(stats.depth_used, torch.tensor([4, 4]))
    assert stats.shared_features.shape == (2, 64, 8, 8)

    loss = F.cross_entropy(stats.logits, torch.tensor([0, 1]))
    assert torch.isfinite(loss)
    loss.backward()
    for param in model.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()
