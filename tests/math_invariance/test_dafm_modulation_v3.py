"""DAFM 深度感知特征调制 —— 数学原理验收。

文档 `INVARIANTS_AND_AUDIT.md` §1.2.5 只给了两行：

    F_d = γ_d ⊙ pooled + β_d
    其中 γ_d, β_d = Linear_d(one_hot(d))

本测试只锁数学，不锁实现写法：

1. ``one_hot(d)`` 是标准基向量，所以 ``Linear(one_hot(d)) = W[d] + b``，
   γ_d / β_d 只依赖深度 d，与 token 内容、batch 位置无关。
2. γ_d 是逐通道缩放，β_d 是逐通道平移；通道之间不混合。
3. one-hot 的结构性后果：梯度只落在出现过该深度的参数行上。
4. 调制作用在 ROI 池化之后的特征上，早于 LayerNorm。

独立参照实现 ``_reference_modulation`` 用显式循环按文档公式计算，
不复用模块内部的任何辅助函数。
"""

from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

torch = pytest.importorskip("torch")


# =============================================================================
# 最小 domain mock（forward 只访问 region.x1..y2 与 depth）
# =============================================================================


@dataclass
class _Region:
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class _Token:
    region: _Region
    depth: int


@dataclass
class _SplitResult:
    num_tokens: int
    tokens: List[_Token]


def _make_split_results(depths_per_sample: List[List[int]]) -> List[_SplitResult]:
    results = []
    for b, depths in enumerate(depths_per_sample):
        tokens = []
        for i, depth in enumerate(depths):
            x1 = (i % 4) * 8 + b * 8
            y1 = (i // 4) * 8
            tokens.append(_Token(region=_Region(x1, y1, x1 + 8, y1 + 8), depth=depth))
        results.append(_SplitResult(num_tokens=len(tokens), tokens=tokens))
    return results


def _make_embed(dim: int = 16, max_level: int = 3, use_dynamic_weight: bool = True):
    from fractal_curve_vit.core.contract import FractalViTConfig, derive_static_spec
    from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed

    torch.manual_seed(42)
    cfg = FractalViTConfig(
        channels=3,
        dim=dim,
        heads=1,
        dim_head=dim,
        num_classes=2,
        base_patch_size=4,
        conv_layers=2,
        use_batch_norm=False,
        use_dynamic_weight=use_dynamic_weight,
        rope_mode="none",
    )
    embed = HilbertNativePatchEmbed(cfg, derive_static_spec(cfg))
    embed.eval()
    return embed


def _reference_modulation(embed, pooled, depths):
    """文档公式的独立实现：逐 token 显式取 one-hot 行。"""
    w_gamma = embed.depth_gamma.weight
    b_gamma = embed.depth_gamma.bias
    w_beta = embed.depth_beta.weight
    b_beta = embed.depth_beta.bias

    out = torch.empty_like(pooled)
    for i, d in enumerate(depths.tolist()):
        # nn.Linear 权重形状 [dim, max_level+1]，one-hot(d) 命中第 d 列：
        # Linear(one_hot(d)) = W[:, d] + b
        gamma_d = w_gamma[:, d] + b_gamma
        beta_d = w_beta[:, d] + b_beta
        out[i] = gamma_d * pooled[i] + beta_d  # F_d = γ_d ⊙ pooled + β_d
    return out


# =============================================================================
# 1. γ_d / β_d 就是 Linear(one_hot(d)) 的第 d 行
# =============================================================================


def test_gamma_beta_are_onehot_linear_rows():
    embed = _make_embed(dim=16, max_level=3)
    dim, max_level = embed.dim, embed.level_capacity

    zeros = torch.zeros(max_level + 1, dim)
    ones = torch.ones(max_level + 1, dim)
    depths = torch.arange(max_level + 1, dtype=torch.long)

    f_zero = embed._apply_depth_modulation(zeros, depths)
    f_one = embed._apply_depth_modulation(ones, depths)

    # pooled = 0 → F_d = β_d
    expected_beta = embed.depth_beta.weight[:, depths].T + embed.depth_beta.bias
    torch.testing.assert_close(f_zero, expected_beta, rtol=0, atol=1e-6)

    # pooled = 1 → F_d - β_d = γ_d
    expected_gamma = embed.depth_gamma.weight[:, depths].T + embed.depth_gamma.bias
    torch.testing.assert_close(f_one - f_zero, expected_gamma, rtol=0, atol=1e-6)


# =============================================================================
# 2. 与文档公式逐深度一致
# =============================================================================


@pytest.mark.parametrize("depth_value", [0, 1, 2, 3])
def test_matches_documented_formula_per_depth(depth_value: int):
    embed = _make_embed(dim=16, max_level=3)
    torch.manual_seed(7)
    pooled = torch.randn(5, embed.dim)
    depths = torch.full((5,), depth_value, dtype=torch.long)

    out = embed._apply_depth_modulation(pooled, depths)
    expected = _reference_modulation(embed, pooled, depths)

    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)


def test_matches_documented_formula_mixed_depths():
    embed = _make_embed(dim=16, max_level=3)
    torch.manual_seed(11)
    pooled = torch.randn(8, embed.dim)
    depths = torch.tensor([0, 3, 1, 2, 3, 0, 1, 2], dtype=torch.long)

    out = embed._apply_depth_modulation(pooled, depths)
    expected = _reference_modulation(embed, pooled, depths)

    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)


# =============================================================================
# 3. 逐通道仿射：通道不混合
# =============================================================================


def test_modulation_is_per_channel_affine_without_cross_channel_mixing():
    embed = _make_embed(dim=16, max_level=3)
    torch.manual_seed(3)
    x = torch.randn(4, embed.dim)
    y = torch.randn(4, embed.dim)
    depths = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    fx = embed._apply_depth_modulation(x, depths)
    fy = embed._apply_depth_modulation(y, depths)
    gamma = embed.depth_gamma.weight[:, depths].T + embed.depth_gamma.bias

    # 仿射性：F(x) - F(y) = γ_d ⊙ (x - y)
    torch.testing.assert_close(fx - fy, gamma * (x - y), rtol=1e-6, atol=1e-6)

    # 只扰动一个通道，其余通道不变
    channel = 5
    x_pert = x.clone()
    x_pert[:, channel] += 3.0
    delta = embed._apply_depth_modulation(x_pert, depths) - fx
    other = torch.cat([delta[:, :channel], delta[:, channel + 1 :]], dim=1)
    assert torch.all(other == 0), "非目标通道被改动 → 出现了跨通道混合"
    assert torch.all(delta[:, channel] != 0)


# =============================================================================
# 4. 只依赖深度：与 token 内容、batch 位置无关
# =============================================================================


def test_modulation_depends_only_on_depth_and_is_permutation_equivariant():
    embed = _make_embed(dim=16, max_level=3)
    torch.manual_seed(5)
    pooled = torch.randn(6, embed.dim)
    depths = torch.tensor([1, 2, 1, 3, 2, 1], dtype=torch.long)

    out = embed._apply_depth_modulation(pooled, depths)

    # 同深度 token 收到同一组 (γ_d, β_d)：换成别的内容，差值只按 γ_d 缩放
    same_depth = (depths == 1).nonzero(as_tuple=False).flatten()
    for i in same_depth.tolist():
        for j in same_depth.tolist():
            gamma_d = embed.depth_gamma.weight[:, 1] + embed.depth_gamma.bias
            torch.testing.assert_close(
                out[i] - out[j], gamma_d * (pooled[i] - pooled[j]), rtol=1e-6, atol=1e-6
            )

    # 置换等变：打乱 token 顺序，输出跟着打乱
    perm = torch.tensor([3, 0, 5, 1, 4, 2], dtype=torch.long)
    out_perm = embed._apply_depth_modulation(pooled[perm], depths[perm])
    torch.testing.assert_close(out_perm, out[perm], rtol=0, atol=1e-6)


# =============================================================================
# 5. one-hot 结构的梯度后果：只有用到的深度行拿到梯度
# =============================================================================


def test_gradients_land_only_on_used_depth_rows():
    embed = _make_embed(dim=16, max_level=3)
    embed.train()
    torch.manual_seed(13)
    pooled = torch.randn(4, embed.dim, requires_grad=True)
    depths = torch.tensor([1, 1, 2, 1], dtype=torch.long)

    out = embed._apply_depth_modulation(pooled, depths)
    loss = (out * torch.arange(1, embed.dim + 1, dtype=out.dtype)).sum()
    loss.backward()

    grad_gamma = embed.depth_gamma.weight.grad
    grad_beta = embed.depth_beta.weight.grad
    assert grad_gamma is not None and grad_beta is not None

    # 未出现的深度列梯度严格为 0（one-hot 的结构性后果）
    for unused in (0, 3):
        assert torch.all(grad_gamma[:, unused] == 0)
        assert torch.all(grad_beta[:, unused] == 0)

    # 出现的行梯度 = Σ_{i: d_i = d} ∂L/∂F_i ⊙ pooled_i
    dloss_dout = torch.arange(1, embed.dim + 1, dtype=out.dtype).expand_as(out)
    for used in (1, 2):
        rows = (depths == used).nonzero(as_tuple=False).flatten()
        expected_gamma = (dloss_dout[rows] * pooled[rows]).sum(dim=0)
        expected_beta = dloss_dout[rows].sum(dim=0)
        torch.testing.assert_close(grad_gamma[:, used], expected_gamma, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(grad_beta[:, used], expected_beta, rtol=1e-5, atol=1e-5)

    # 偏置对所有 token 累加，不受深度稀疏影响。
    # β 直接加在 F 上 → ∂L/∂b_β = Σ_i ∂L/∂F_i
    # γ 乘在 pooled 上 → ∂L/∂b_γ = Σ_i ∂L/∂F_i ⊙ pooled_i
    torch.testing.assert_close(
        embed.depth_gamma.bias.grad,
        (dloss_dout * pooled).sum(dim=0),
        rtol=1e-5,
        atol=1e-5,
    )
    torch.testing.assert_close(
        embed.depth_beta.bias.grad, dloss_dout.sum(dim=0), rtol=1e-5, atol=1e-5
    )


# =============================================================================
# 6. 关闭时是恒等，且不产生任何深度参数
# =============================================================================


def test_disabled_dafm_is_identity_without_parameters():
    embed = _make_embed(dim=16, max_level=3, use_dynamic_weight=False)
    assert embed.depth_gamma is None and embed.depth_beta is None
    assert not any("depth_gamma" in n or "depth_beta" in n for n, _ in embed.named_parameters())

    torch.manual_seed(17)
    pooled = torch.randn(4, embed.dim)
    depths = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    torch.testing.assert_close(embed._apply_depth_modulation(pooled, depths), pooled)


# =============================================================================
# 7. 模型路径：调制发生在 ROI 池化之后、LayerNorm 之前
# =============================================================================


def test_forward_applies_modulation_to_pooled_features_before_norm():
    embed = _make_embed(dim=16, max_level=8, use_dynamic_weight=True)
    assert embed.rope_fractal is None, "本用例要求无 RoPE，才能直接比对 LayerNorm 输出"

    torch.manual_seed(19)
    images = torch.randn(2, 3, 32, 32)
    split_results = _make_split_results([[1, 5], [2, 6]])

    captured = {}
    real = embed._apply_depth_modulation

    def spy(pooled, depths):
        captured["pooled"] = pooled.detach().clone()
        captured["depths"] = depths.detach().clone()
        return real(pooled, depths)

    embed._apply_depth_modulation = spy
    out = embed(images, split_results)

    pooled = captured["pooled"]
    depths = captured["depths"]
    assert pooled.shape == (4, embed.dim)
    assert depths.tolist() == [1, 5, 2, 6]

    expected = embed.norm(_reference_modulation(embed, pooled, depths))

    # token 槽位 i+1 对应 batch 内第 i 个 region
    got = torch.stack(
        [
            out.tokens[0, 1],
            out.tokens[0, 2],
            out.tokens[1, 1],
            out.tokens[1, 2],
        ]
    )
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)

    # 关闭调制后同一模型输出必须不同（调制确实进入了主路径）
    embed._apply_depth_modulation = lambda pooled, depths: pooled
    out_identity = embed(images, split_results)
    assert not torch.allclose(out_identity.tokens, out.tokens)


# =============================================================================
# 8. 热路径无 host 同步
# =============================================================================


def test_hot_path_has_no_host_sync():
    from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed

    src = inspect.getsource(HilbertNativePatchEmbed._apply_depth_modulation)
    for banned in (".item(", ".tolist(", ".cpu(", "torch._dynamo.disable", "for "):
        assert banned not in src, f"热路径出现 {banned!r}"
