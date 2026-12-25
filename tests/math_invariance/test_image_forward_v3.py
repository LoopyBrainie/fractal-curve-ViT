"""图像入口的数据流契约。

未使用的槽位深度是 -1，不是 0。布尔掩码形状 ``[B, 1, 1, S]``，
True 表示可以关注。槽位 0 是 CLS，始终有效。padding 的取值不能改变 CLS logits。
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.models.manifold_attention import attention_mask_from_depths
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed


class _Token:
    def __init__(self, depth: int, index: int) -> None:
        self.depth = depth
        self.region = SimpleNamespace(x1=index * 4, y1=0, x2=index * 4 + 4, y2=4)

    def to_levels_info(self, max_level: int) -> torch.Tensor:
        row = torch.zeros(max_level + 1, dtype=torch.long)
        row[-1] = self.depth
        return row


def _splits() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(num_tokens=1, tokens=[_Token(2, 0)]),
        SimpleNamespace(num_tokens=3, tokens=[_Token(3, i) for i in range(3)]),
    ]


def test_unused_slots_are_padding_and_cls_stays_valid() -> None:
    cfg = FractalViTConfig(
        channels=3,
        dim=32,
        heads=1,
        dim_head=32,
        num_classes=3,
        conv_layers=1,
        use_batch_norm=False,
    )
    embed = HilbertNativePatchEmbed(cfg, derive_static_spec(cfg))
    images = torch.randn(2, 3, 32, 32)
    output = embed(images, _splits())
    depths = output.levels_info[..., -1]
    torch.testing.assert_close(depths[0], torch.tensor([0, 2, -1, -1]))
    torch.testing.assert_close(depths[1], torch.tensor([0, 3, 3, 3]))
    assert torch.all(output.levels_info[:, 0, 0] == -1)

    mask = attention_mask_from_depths(depths)
    assert mask.shape == (2, 1, 1, 4)
    assert mask.dtype == torch.bool
    expected = torch.tensor(
        [[[[True, True, False, False]]], [[[True, True, True, True]]]]
    )
    assert torch.equal(mask, expected)


def test_padding_cannot_change_cls_logits() -> None:
    torch.manual_seed(0)
    model = FractalCurveViT(
        FractalViTConfig(
            dim=32,
            heads=1,
            dim_head=32,
            override_mlp_dim=64,
            num_classes=3,
            depth=1,
            conv_layers=1,
            use_batch_norm=False,
        )
    )
    model.eval()
    images = torch.randn(2, 3, 32, 32)
    clean = model.forward_image(images, _splits())
    from fractal_curve_vit.core.levels_info import LevelsInfo

    embedded = model.patch_embed(images, _splits())
    info = LevelsInfo(embedded.levels_info, model.level_capacity)
    poisoned = embedded.tokens.detach().clone()
    poisoned[:, 0:1] = model.cls_token.detach().expand(poisoned.shape[0], -1, -1)
    poisoned[0, 2] = 1.0e3
    poisoned[0, 3] = -1.0e3
    mask = attention_mask_from_depths(info.depths)
    masked = model(poisoned, info, mask)
    leaked = model(poisoned, info, None)
    torch.testing.assert_close(masked.logits, clean.logits, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(leaked.logits, clean.logits, atol=1e-4, rtol=1e-4)
    assert clean.logits.shape == (2, 3)
    assert torch.equal(clean.num_tokens, torch.tensor([1, 3]))
    assert clean.shared_features is not None
    assert clean.shared_features.shape[0] == 2
    assert clean.shared_features.shape[1] == 32
    assert model.depth == 1
    fresh = FractalCurveViT(
        FractalViTConfig(dim=32, heads=1, dim_head=32, override_mlp_dim=64, num_classes=3)
    )
    assert len(fresh.blocks) == 12
