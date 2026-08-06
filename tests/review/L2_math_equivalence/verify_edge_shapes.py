"""运行时验证 — ShapeStabilizer 边缘 Shape 压力测试.

执行:`python tests/review/L2_math_equivalence/verify_edge_shapes.py`
退出码:0 = PASS,非 0 = FAIL。

覆盖:
- get_nearest_bucket_tensor k.shape ∈ {[1], [8], [128], [1024]}
- pad_to_bucket K ∈ {128, 256, 1024}, D ∈ {32, 64, 128}（输出固定 max_bucket=2048）
- 桶越界 k > 2048, k == 2048, k < 64
- batch B ∈ {1, 4, 16}

L3 重构后契约:pad_to_bucket / pad_coordinates 输出形状固定为 max_bucket=2048。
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


def main() -> int:
    import torch
    from fractal_curve_vit.utils.shape_stabilizer import ShapeStabilizer

    torch.manual_seed(42)
    failures = 0
    stab = ShapeStabilizer()

    banner("get_nearest_bucket(k) — k.shape 压力")
    for shape, label in [
        ([1], "scalar [1]"),
        ([8], "vector [8]"),
        ([128], "mid [128]"),
        ([1024], "large [1024]"),
    ]:
        gen = torch.Generator().manual_seed(42)
        k = torch.randint(1, 4096, shape, generator=gen)
        try:
            # V2 API: get_nearest_bucket(Tensor) -> Tensor (shape-preserved)
            out = stab.get_nearest_bucket(k)
            if not check(out.shape == k.shape, f"k.shape={shape} -> out.shape={tuple(out.shape)}"):
                failures += 1
        except Exception as e:
            if not check(False, f"k.shape={shape} 异常: {e}"):
                failures += 1

    banner("桶越界:k > 2048, k == 2048, k < 64")
    boundary_cases = [
        (1, 64), (63, 64), (64, 64), (65, 128),
        (2048, 2048), (2049, 2048), (5000, 2048),
    ]
    for k, expected in boundary_cases:
        k_t = torch.tensor([k])
        # V2 API: get_nearest_bucket(Tensor) -> Tensor
        out = stab.get_nearest_bucket(k_t)
        if not check(out.item() == expected, f"k={k} -> out={out.item()} (期望 {expected})"):
            failures += 1

    banner("pad_to_bucket — B × K × D 组合(B=1,4,16;K=128,256,1024;D=32,64,128)")
    for B in [1, 4, 16]:
        for K in [128, 256, 1024]:
            for D in [32, 64, 128]:
                gen = torch.Generator().manual_seed(42)
                tokens = torch.randn(B, K, D, generator=gen)
                levels = torch.ones(B, K, dtype=torch.long)
                lengths = torch.full((B,), K, dtype=torch.long)
                try:
                    # V2 签名: pad_to_bucket(..., max_len=Tensor) -> 4-tuple
                    t, l, ln, m = stab.pad_to_bucket(
                        tokens, levels, lengths, max_len=torch.tensor(K)
                    )
                    # L3 重构后:输出固定 max_bucket=2048,不论 K 大小
                    expected_K = 2048
                    if not check(
                        t.shape == (B, expected_K, D),
                        f"B={B}, K={K}, D={D}: t.shape={tuple(t.shape)} (L3 期望 ({B},{expected_K},{D}))",
                    ):
                        failures += 1
                    if not check(
                        l.shape == (B, expected_K),
                        f"B={B}, K={K}, D={D}: l.shape={tuple(l.shape)} (L3 期望 ({B},{expected_K}))",
                    ):
                        failures += 1
                except Exception as e:
                    if not check(False, f"B={B}, K={K}, D={D} 异常: {e}"):
                        failures += 1

    banner("pad_to_bucket 截断路径:K > max_bucket")
    for K in [2200, 3000]:
        gen = torch.Generator().manual_seed(42)
        tokens = torch.randn(1, K, 16, generator=gen)
        levels = torch.ones(1, K, dtype=torch.long)
        lengths = torch.tensor([K])
        # 4-tuple unpack;L3 重构后输出固定 max_bucket=2048
        t, l, _, _ = stab.pad_to_bucket(tokens, levels, lengths, max_len=torch.tensor(K))
        if not check(t.shape == (1, 2048, 16), f"K={K} -> t.shape={tuple(t.shape)}"):
            failures += 1
        if not check(l.shape == (1, 2048), f"K={K} -> l.shape={tuple(l.shape)}"):
            failures += 1

    # L3 重构后:pad_to_bucket 输出固定 max_bucket=2048, mask 长度固定 2048
    banner("pad_to_bucket 内置 mask — 边界 lengths(K 任意)与 fixed max_bucket")
    for k in [1, 32, 64, 128, 256, 1024, 2048]:
        tokens = torch.randn(1, k, 4)
        levels = torch.zeros(1, k, dtype=torch.long)
        lengths = torch.tensor([k])
        _, _, _, mask = stab.pad_to_bucket(tokens, levels, lengths)
        # L3 重构后:mask 长度固定为 max_bucket=2048
        if not check(
            mask.shape == (1, 2048),
            f"k={k} -> mask.shape={tuple(mask.shape)} (L3 期望 (1, 2048))",
        ):
            failures += 1
        if not check(mask.dtype == torch.bool, f"mask.dtype={mask.dtype}"):
            failures += 1

    banner("pad_coordinates — padding 与截断(L3 fixed max_bucket)")
    coords = torch.tensor([[[1.0, 2.0]]])
    c, lv = stab.pad_coordinates(coords, torch.tensor([[1]]), k_bucket=torch.tensor(8))
    # L3 重构后:输出固定 max_bucket=2048
    if not check(c.shape == (1, 2048, 2), f"padding: coords.shape={tuple(c.shape)} (L3 期望 (1, 2048, 2))"):
        failures += 1
    if not check(lv.shape == (1, 2048), f"padding: levels.shape={tuple(lv.shape)} (L3 期望 (1, 2048))"):
        failures += 1
    coords2 = torch.randn(1, 100, 2)
    c2, lv2 = stab.pad_coordinates(
        coords2, torch.ones(1, 100, dtype=torch.long), k_bucket=torch.tensor(50)
    )
    if not check(c2.shape == (1, 2048, 2), f"K=100 < max_bucket: coords.shape={tuple(c2.shape)} (L3 期望 (1, 2048, 2))"):
        failures += 1

    print()
    if failures == 0:
        print("RESULT: PASS")
        return 0
    print(f"RESULT: FAIL ({failures} failures)")
    return 1


if __name__ == "__main__":
    sys.exit(main())