"""运行时验证 — torch.compile graph_break_count == 0 审计.

3D 审查第三维 — 图完整性(L3)。

执行:`python tests/review/L3_graph_integrity/verify_graph_breaks.py`
退出码:0 = PASS,非 0 = FAIL。

使用 `torch._dynamo.explain` 对每个模块的代表入口跑 trace,断言
graph_break_count == 0 且每个 explain 至少进入 1 个 graph。

覆盖范围
========
1. core/constants.py:
   - HilbertTopologyLUT[dirs, quads] — buffer 索引
   - HilbertTopologyLUT.geom_map_table[batched] — batched 索引
   - 纯 Python 函数(clamp_temperature / quadtree_node_count /
     compute_k_bounds)不参与 torch.compile trace 路径,不在 L3 审计范围。

2. utils/shape_stabilizer.py:
   - ShapeStabilizer.get_nearest_bucket(k) — Tensor-only 桶选择
   - ShapeStabilizer.pad_to_bucket(...) — fixed max_bucket padding
   - ShapeStabilizer.pad_coordinates(...) — fixed max_bucket padding

3. utils/lazy_diagnostics.py:
   - LazyDiagnostics 构造 + __getitem__ — 惰性求值包装

3D 审查标准:graph_break_count == 0（torch.compile 全图捕获）。
"""
from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))


def banner(label: str) -> None:
    print(f"\n=== {label} ===")


def check(cond: bool, msg: str) -> bool:
    status = "OK" if cond else "FAIL"
    print(f"  [{status}] {msg}")
    return cond


def _explain_summary(exp) -> tuple[int, int]:
    """返回 (graph_break_count, graph_count) 元组。"""
    return exp.graph_break_count, exp.graph_count


def main() -> int:
    import torch
    from fractal_curve_vit.core.constants import HilbertTopologyLUT
    from fractal_curve_vit.utils.lazy_diagnostics import LazyDiagnostics
    from fractal_curve_vit.utils.shape_stabilizer import ShapeStabilizer

    failures = 0
    GRAPH_BREAK_MAX = 0  # 3D 审查标准:零图断裂

    # ==================================================================
    # core/constants.py 审计
    # ==================================================================
    banner("core/constants.py — HilbertTopologyLUT[dirs, quads] (Tensor 索引)")
    lut = HilbertTopologyLUT()
    dirs = torch.tensor([0, 1, 2, 3])
    quads = torch.tensor([0, 1, 2, 3])

    def use_lut_next(d, q):
        return lut.next_dir_table[d, q]

    exp = torch._dynamo.explain(use_lut_next)(dirs, quads)
    bc, gc = _explain_summary(exp)
    if not check(
        bc <= GRAPH_BREAK_MAX and gc >= 1,
        f"next_dir_table 索引:breaks={bc}(期望 0), graphs={gc}(期望 ≥ 1)",
    ):
        failures += 1

    banner("core/constants.py — HilbertTopologyLUT.geom_map_table[batched]")
    d_b = torch.tensor([[0, 1], [2, 3]])
    q_b = torch.tensor([[0, 1], [2, 3]])

    def use_lut_geom(d, q):
        return lut.geom_map_table[d, q]

    exp = torch._dynamo.explain(use_lut_geom)(d_b, q_b)
    bc, gc = _explain_summary(exp)
    if not check(
        bc <= GRAPH_BREAK_MAX and gc >= 1,
        f"geom_map_table 批索引:breaks={bc}(期望 0), graphs={gc}(期望 ≥ 1)",
    ):
        failures += 1

    # ==================================================================
    # utils/shape_stabilizer.py 审计
    # ==================================================================
    stab = ShapeStabilizer()

    banner("shape_stabilizer.py — get_nearest_bucket(k) (Tensor-only 桶选择)")
    def use_gnb(k):
        return stab.get_nearest_bucket(k)

    exp = torch._dynamo.explain(use_gnb)(torch.tensor([1, 100, 5000]))
    bc, gc = _explain_summary(exp)
    if not check(
        bc <= GRAPH_BREAK_MAX and gc >= 1,
        f"get_nearest_bucket:breaks={bc}(期望 0), graphs={gc}(期望 ≥ 1)",
    ):
        failures += 1

    banner("shape_stabilizer.py — pad_to_bucket(...) (fixed max_bucket,核心审计)")
    tokens = torch.randn(2, 100, 16)
    levels = torch.ones(2, 100, dtype=torch.long)
    lengths = torch.tensor([80, 90])

    def use_pad(t, l, ln, ml):
        return stab.pad_to_bucket(t, l, ln, max_len=ml)

    exp = torch._dynamo.explain(use_pad)(tokens, levels, lengths, torch.tensor(128))
    bc, gc = _explain_summary(exp)
    if not check(
        bc <= GRAPH_BREAK_MAX and gc >= 1,
        f"pad_to_bucket:breaks={bc}(期望 0), graphs={gc}(期望 ≥ 1)",
    ):
        failures += 1
    if exp.break_reasons:
        print(f"    break_reasons: {[r.reason[:60] for r in exp.break_reasons]}")

    # 验证:实际输出形状是 fixed max_bucket = 8192 (静态形状契约，对齐 INVARIANTS §2.4)
    out = stab.pad_to_bucket(tokens, levels, lengths, max_len=torch.tensor(128))
    if not check(
        out[0].shape == (2, stab._max_bucket, 16),
        f"pad_to_bucket 输出形状={tuple(out[0].shape)} (期望 (2, {stab._max_bucket}, 16))",
    ):
        failures += 1
    if not check(
        out[3].shape == (2, stab._max_bucket),
        f"attn_mask 形状={tuple(out[3].shape)} (期望 (2, {stab._max_bucket}))",
    ):
        failures += 1

    banner("shape_stabilizer.py — pad_coordinates(...) (fixed max_bucket)")
    coords = torch.randn(1, 3, 2)
    coords_levels = torch.tensor([[1, 2, 3]])

    def use_coords(c, l, kb):
        return stab.pad_coordinates(c, l, k_bucket=kb)

    exp = torch._dynamo.explain(use_coords)(coords, coords_levels, torch.tensor(8))
    bc, gc = _explain_summary(exp)
    if not check(
        bc <= GRAPH_BREAK_MAX and gc >= 1,
        f"pad_coordinates:breaks={bc}(期望 0), graphs={gc}(期望 ≥ 1)",
    ):
        failures += 1
    c_out, lv_out = stab.pad_coordinates(coords, coords_levels, k_bucket=torch.tensor(8))
    if not check(
        c_out.shape == (1, stab._max_bucket, 2),
        f"pad_coordinates coords 形状={tuple(c_out.shape)} (期望 (1, {stab._max_bucket}, 2))",
    ):
        failures += 1

    # ==================================================================
    # utils/lazy_diagnostics.py 审计
    # ==================================================================
    banner("lazy_diagnostics.py — LazyDiagnostics 构造 + __getitem__")

    class _MockModel:
        def _fill_lazy_diagnostics(self, target) -> None:
            target._filled = {"entropy": 0.5, "depth_used": 3}

    model = _MockModel()

    def use_lazy():
        diag = LazyDiagnostics(model)
        val = diag["entropy"]
        return torch.tensor(val)

    exp = torch._dynamo.explain(use_lazy)()
    bc, gc = _explain_summary(exp)
    if not check(
        bc <= GRAPH_BREAK_MAX and gc >= 1,
        f"LazyDiagnostics:breaks={bc}(期望 0), graphs={gc}(期望 ≥ 1)",
    ):
        failures += 1

    print()
    if failures == 0:
        print("RESULT: PASS (3D 审查 L3 图完整性 — graph_break_count == 0 全模块达成)")
        return 0
    print(f"RESULT: FAIL ({failures} failures)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
