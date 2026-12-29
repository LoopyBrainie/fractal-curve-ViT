"""L3 图完整性审查脚本（独立运行，exit code 0 表示 graph_break_count == 0）。

验证：
1. ``pool="cls"`` 训练态前向（含 ``probe_child_weights`` + ``Newton-IFT`` + ``STE-2c``）零图断裂；
2. ``pool="measure"`` 训练态前向零图断裂；
3. 两轮多分辨率切换（``64×64 -> 128×128 -> 64×64``）零图断裂。
"""

from __future__ import annotations

import sys

import torch

from fractal_curve_vit.core.contract import fractal_vit_config
from fractal_curve_vit.models.fractal_vit import FractalCurveViT


def _check_zero_breaks(name: str, model: FractalCurveViT, images: torch.Tensor) -> None:
    torch._dynamo.reset()
    explanation = torch._dynamo.explain(model)(images)
    count = explanation.graph_break_count
    print(f"[L3] {name}: graph_break_count={count}")
    if count != 0:
        for reason in explanation.break_reasons:
            print(f"  break reason: {reason}", file=sys.stderr)
        sys.exit(1)


def main() -> int:
    for pool in ("cls", "measure"):
        cfg = fractal_vit_config(
            dim=64,
            heads=2,
            dim_head=32,
            num_classes=10,
            depth=2,
            pool=pool,  # type: ignore[arg-type]
            rope_phys_ratio=0.50,
            use_tree_bias=True,
            use_attn_measure_bias=True,
        )
        model = FractalCurveViT(cfg)
        model.train()
        _check_zero_breaks(f"{pool}@64x64", model, torch.randn(2, 3, 64, 64))
        _check_zero_breaks(f"{pool}@128x128", model, torch.randn(2, 3, 128, 128))
        _check_zero_breaks(f"{pool}@64x64_round2", model, torch.randn(2, 3, 64, 64))
    print("[L3] ALL PASSED: graph_break_count == 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
