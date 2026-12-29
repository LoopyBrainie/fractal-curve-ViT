"""4 条跨阶段防漂移契约门禁（``STE-2c`` 探测与前向等价、零副作用、2 跳偶极、compile 零图断裂）。"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fractal_curve_vit.core.contract import fractal_vit_config
from fractal_curve_vit.models.fractal_path import FractalGeometry
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.models.hilbert_splitter import attach_ste2c_counterfactual


def _make_model(pool: str, *, use_tree_bias: bool = False, use_attn_measure_bias: bool = False) -> FractalCurveViT:
    cfg = fractal_vit_config(
        dim=64,
        heads=2,
        dim_head=32,
        num_classes=10,
        depth=2,
        pool=pool,  # type: ignore[arg-type]
        rope_phys_ratio=0.50,
        use_tree_bias=use_tree_bias,
        use_attn_measure_bias=use_attn_measure_bias,
    )
    return FractalCurveViT(cfg)


def test_gate1_probe_matches_real_attention_cls_and_measure() -> None:
    """门禁 1：probe_child_weights 与真实 Attention 前向第 0 行条件权重误差 < 1e-6 (FP32)。"""
    torch.manual_seed(42)
    for pool in ("cls", "measure"):
        model = _make_model(pool, use_tree_bias=True, use_attn_measure_bias=True)
        model.eval()
        grid = model.candidate_grid
        assert grid is not None
        block0 = model.blocks[0]
        attn = block0.attention
        cand_geom = model._static_cand_geom()

        bsz = 2
        x_all = torch.randn(bsz, grid.num_candidates, model.dim)
        x_ch = x_all[:, grid.child_idx]  # [B, 84, 4, D]
        child_geom = cand_geom.slice_children(grid.child_idx)

        if pool == "cls":
            probe_tok = torch.randn(bsz, 1, model.dim)
            probe_prior = None
            u_agg = block0.norm1(probe_tok)
        else:
            probe_tok = torch.randn(bsz, 8, model.dim)
            probe_prior = F.softmax(torch.randn(bsz, 8), dim=-1)
            u_agg = torch.einsum("bk,bkd->bd", probe_prior, block0.norm1(probe_tok)).unsqueeze(1)

        w_probe = block0.probe_child_weights(x_ch, child_geom, probe_tok, probe_prior)

        # 对第 0 个内部节点的 4 个兄弟执行真实 QK 点积比对
        n0 = 0
        c_idx = grid.child_idx[n0]  # [4]
        g_pair = FractalGeometry(
            cx_cy=torch.cat((torch.zeros(bsz, 1, 2), cand_geom.cx_cy[c_idx].unsqueeze(0).expand(bsz, -1, -1)), dim=1),
            cos_phi=torch.cat((torch.ones(bsz, 1, cand_geom.cos_phi.shape[-1]), cand_geom.cos_phi[c_idx].unsqueeze(0).expand(bsz, -1, -1)), dim=1),
            sin_phi=torch.cat((torch.zeros(bsz, 1, cand_geom.sin_phi.shape[-1]), cand_geom.sin_phi[c_idx].unsqueeze(0).expand(bsz, -1, -1)), dim=1),
            q_loc=torch.cat((torch.zeros(bsz, 1, cand_geom.q_loc.shape[-1], dtype=torch.long), cand_geom.q_loc[c_idx].unsqueeze(0).expand(bsz, -1, -1)), dim=1),
            depths=torch.cat((torch.zeros(bsz, 1, dtype=torch.long), cand_geom.depths[c_idx].unsqueeze(0).expand(bsz, -1)), dim=1),
            root_id=torch.zeros(bsz, 5, dtype=torch.long),
        )
        u_seq = torch.cat((u_agg, block0.norm1(x_ch[:, n0])), dim=1)
        q, k, _ = attn._prepare_qk(u_seq, g_pair, query_only=False)
        tau = attn._head_tau(q.device)
        scores = torch.matmul(q * tau * attn.scale, k.transpose(-2, -1))  # [B, H, 5, 5]
        add_bias = attn._build_additive_bias(g_pair, None, None, q)
        if add_bias is not None:
            scores = scores + add_bias
        w_ref = F.softmax(scores[:, :, 0, 1:], dim=-1).mean(dim=1)  # [B, 4]

        err = (w_probe[:, n0] - w_ref).abs().max().item()
        assert err < 1e-6, f"pool={pool}: max probe/forward err={err}"


def test_gate2_zero_perturbation_and_no_block0_spurious_grad() -> None:
    """门禁 2：单独反传 STE-2c 分支时，Block[0] 全参数梯度为 None 或全 0。"""
    model = _make_model("cls")
    model.train()
    grid = model.candidate_grid
    assert grid is not None
    cand_geom = model._static_cand_geom()
    x_all = torch.randn(2, grid.num_candidates, model.dim, requires_grad=True)
    scores = torch.randn(2, grid.num_candidates, requires_grad=True)
    dec = model.candidate_splitter(scores, grid)
    child_geom = cand_geom.slice_children(grid.child_idx)
    probe_tok = (model.cls_token.detach() * 0.02).expand(2, -1, -1)
    w_ch = model.blocks[0].probe_child_weights(x_all[:, grid.child_idx].detach(), child_geom, probe_tok)
    x_tilde = attach_ste2c_counterfactual(x_all, dec, w_ch, grid)
    x_leaves = x_all.gather(1, dec.selected_idx.unsqueeze(-1).expand(-1, -1, model.dim))
    assert (x_tilde - x_leaves).abs().max().item() == 0.0

    model.zero_grad(set_to_none=True)
    x_tilde.sum().backward()
    for name, p in model.blocks[0].named_parameters():
        assert p.grad is None or p.grad.abs().max().item() == 0.0, f"Spurious grad on block0.{name}"


def test_gate3_2hop_grandparent_dipole_gradient() -> None:
    """门禁 3：2 跳孙代偶极根梯度非零（防止退化为逐跳差分）。"""
    model = _make_model("measure")
    model.train()
    grid = model.candidate_grid
    assert grid is not None
    cand_geom = model._static_cand_geom()
    x_all = torch.zeros(1, grid.num_candidates, model.dim)
    x_all[:, grid.num_internal :] = 1.0
    scores = torch.randn(1, grid.num_candidates, requires_grad=True)
    dec = model.candidate_splitter(scores, grid)
    child_geom = cand_geom.slice_children(grid.child_idx)
    probe_tok = torch.randn(1, 64, model.dim)
    probe_prior = F.softmax(torch.zeros(1, 64), dim=-1)
    w_ch = model.blocks[0].probe_child_weights(x_all[:, grid.child_idx].detach(), child_geom, probe_tok, probe_prior)
    x_tilde = attach_ste2c_counterfactual(x_all, dec, w_ch, grid)
    x_tilde.sum().backward()
    assert scores.grad is not None
    assert scores.grad[:, :4].abs().sum().item() > 0.0


def test_gate4_dynamo_zero_graph_breaks_both_pools() -> None:
    """门禁 4：pool='cls' 与 pool='measure' 在 torch._dynamo.explain 下 graph_break_count == 0。"""
    for pool in ("cls", "measure"):
        model = _make_model(pool)
        model.train()
        imgs = torch.randn(2, 3, 64, 64)
        explanation = torch._dynamo.explain(model)(imgs)
        assert explanation.graph_break_count == 0, (
            f"pool={pool}: {explanation.graph_break_count} graph breaks: {explanation.break_reasons}"
        )
