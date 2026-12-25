"""L2 Splitters、PatternEncoder、SwiGLU 与 AlphaModulator 验收测试。

覆盖：
1. HilbertOptimalSplitter：
   - A2 确定性：eval() 即使 hard=False 也完全确定；train() + hard=True 也完全确定。
   - Gumbel 上界 clamp：uniform=1.0 时输出与反向梯度均有限。
   - select_topk_ste 零同步接口：返回 (mask_ste, indices)，零图断裂且梯度流向 smoother 与 logit_scale。
2. HilbertOrderedEntmaxSplitter：
   - eval() 和 train(requires_grad=True) 在 torch._dynamo.explain 下 graph_break_count == 0。
   - LOGIT_BOUND 引用 core.constants.LOGIT_CLAMP_BOUND 单一事实源。
3. HilbertPatternEncoder / SwiGLUFFN / AlphaModulator：
   - 零图断裂、BF16 前反向数值与梯度有限。
   - AlphaModulator docstring 与公式一致。
"""

from __future__ import annotations

import inspect

import torch

from fractal_curve_vit.core.constants import HMFT_K_HARD_GLOBAL_POOL, LOGIT_CLAMP_BOUND
from fractal_curve_vit.models.alpha_modulator import AlphaModulator
from fractal_curve_vit.models.hilbert_entmax import HilbertOrderedEntmaxSplitter
from fractal_curve_vit.models.hilbert_splitter import HilbertOptimalSplitter, gumbel_ste
from fractal_curve_vit.models.pattern_encoder import HilbertPatternEncoder
from fractal_curve_vit.models.swiglu import SwiGLUFFN


def _explain(fn, *args) -> tuple[int, int]:
    torch._dynamo.reset()
    exp = torch._dynamo.explain(fn)(*args)
    return exp.graph_break_count, exp.graph_count


def test_h1ss_eval_mode_is_deterministic_even_when_hard_false() -> None:
    splitter = HilbertOptimalSplitter(k=HMFT_K_HARD_GLOBAL_POOL).eval()
    scores = torch.zeros(1, 16)
    first = splitter(scores, hard=False)
    second = splitter(scores, hard=False)
    hard_ref = splitter(scores, hard=True)
    assert torch.equal(first, second)
    assert torch.equal(first, hard_ref)

    # train() + hard=True 仍必须完全确定（A2）
    splitter.train()
    t1 = splitter(scores, hard=True)
    t2 = splitter(scores, hard=True)
    assert torch.equal(t1, t2)
    assert torch.equal(t1, hard_ref)


def test_gumbel_ste_clamps_upper_boundary_one() -> None:
    logits = torch.tensor([[0.1, 0.5, -0.2, 0.8]], requires_grad=True)
    uniform = torch.tensor([[0.0, 1.0, 0.5, 0.25]])
    mask = gumbel_ste(logits, k=2, tau=1.0, gamma=1.0, uniform=uniform, hard=False)
    assert torch.isfinite(mask).all()
    mask.sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_h1ss_select_topk_ste_zero_sync_and_differentiable() -> None:
    splitter = HilbertOptimalSplitter(k=HMFT_K_HARD_GLOBAL_POOL).train()
    assert hasattr(splitter, "select_topk_ste")
    n_cand = max(12, HMFT_K_HARD_GLOBAL_POOL)
    scores = torch.randn(2, n_cand, requires_grad=True)
    order = torch.arange(n_cand).expand(2, -1)
    mask_ste, indices = splitter.select_topk_ste(scores, hard=True, hilbert_order=order)
    assert mask_ste.shape == (2, n_cand)
    assert indices.shape == (2, HMFT_K_HARD_GLOBAL_POOL)
    assert torch.all(mask_ste.gather(-1, indices) == 1.0)
    (mask_ste * torch.arange(n_cand, dtype=torch.float32)).sum().backward()
    assert scores.grad is not None and torch.isfinite(scores.grad).all()
    assert splitter.smoother.conv.weight.grad is not None
    assert torch.isfinite(splitter.smoother.conv.weight.grad).all()
    assert splitter.logit_scale.grad is not None
    assert torch.isfinite(splitter.logit_scale.grad).all()

    splitter.eval()
    breaks, graphs = _explain(
        lambda s, o: splitter.select_topk_ste(s, hard=True, hilbert_order=o),
        scores.detach(),
        order,
    )
    assert breaks == 0
    assert graphs >= 1


def test_entmax_logit_bound_uses_constants_ssot() -> None:
    import fractal_curve_vit.models.hilbert_entmax as entmax_mod

    assert not hasattr(entmax_mod, "LOGIT_BOUND")
    assert entmax_mod.LOGIT_CLAMP_BOUND == LOGIT_CLAMP_BOUND
    src = inspect.getsource(entmax_mod)
    assert "LOGIT_CLAMP_BOUND" in src


def test_entmax_splitter_has_no_graph_break_eval_and_train() -> None:
    splitter = HilbertOrderedEntmaxSplitter(dim=8)
    features = torch.randn(2, 16, 8)
    order = torch.arange(16).expand(2, -1)
    depths = torch.ones(2, 16, dtype=torch.long)

    splitter.eval()
    b_eval, g_eval = _explain(lambda f, o, d: splitter(f, o, d, 4), features, order, depths)
    assert b_eval == 0
    assert g_eval >= 1

    splitter.train()
    f_req = features.clone().requires_grad_(True)
    b_tr, g_tr = _explain(lambda f, o, d: splitter(f, o, d, 4), f_req, order, depths)
    assert b_tr == 0
    assert g_tr >= 1


def test_pattern_encoder_swiglu_alpha_bf16_and_no_graph_break() -> None:
    enc_bf16 = HilbertPatternEncoder(dim=16).to(torch.bfloat16).eval()
    tokens_bf16 = torch.randn(2, 16, 16, dtype=torch.bfloat16)
    order = torch.arange(16).expand(2, -1)
    out_bf16 = enc_bf16(tokens_bf16, order)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.isfinite(out_bf16).all()

    enc = HilbertPatternEncoder(dim=16)
    tokens = torch.randn(2, 16, 16, requires_grad=True)
    out = enc(tokens, order)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()
    b1, g1 = _explain(enc.eval(), tokens.detach(), order)
    assert b1 == 0 and g1 >= 1

    ffn = SwiGLUFFN(dim=16, hidden_dim=64).to(torch.bfloat16)
    x = torch.randn(2, 8, 16, dtype=torch.bfloat16, requires_grad=True)
    y = ffn(x)
    assert y.dtype == torch.bfloat16
    assert torch.isfinite(y).all()
    y.float().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    b2, g2 = _explain(ffn.eval(), x.detach())
    assert b2 == 0 and g2 >= 1

    mod = AlphaModulator()
    assert "alpha_bounded = 2·tanh(alpha_raw/2)" in (inspect.getdoc(__import__("fractal_curve_vit.models.alpha_modulator", fromlist=["*"])) or "")
    b3, g3 = _explain(mod.eval(), torch.tensor([0.5, 1.5]), 2.0)
    assert b3 == 0 and g3 >= 1
