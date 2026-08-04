"""运行时验证 — ShapeStabilizer forward 路径零 .item()/.tolist() 同步.

V2 重构后:
- get_nearest_bucket: Tensor-only API (torch.searchsorted),零 sync
- pad_to_bucket: 单点 .item()（用于 F.pad 内存分配），无 tolist
- pad_coordinates: 单点 .item()（用于 F.pad 内存分配），无 tolist
- pad_attention_mask: 已删除（mask 由 pad_to_bucket 返回）

执行:`python tests/review/L2_math_equivalence/verify_shape_stabilizer_sync.py`
退出码:0 = PASS,非 0 = FAIL。
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path
from unittest.mock import patch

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

    failures = 0
    stab = ShapeStabilizer()
    counters = {"item": 0, "tolist": 0, "caller_in_forward": []}

    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    orig_int = torch.Tensor.__int__

    def item_counter(self, *args, **kwargs):
        counters["item"] += 1
        counters["caller_in_forward"].append(("item", sys._getframe(1).f_code.co_name))
        return orig_item(self, *args, **kwargs)

    def tolist_counter(self, *args, **kwargs):
        counters["tolist"] += 1
        counters["caller_in_forward"].append(("tolist", sys._getframe(1).f_code.co_name))
        return orig_tolist(self, *args, **kwargs)

    def int_counter(self):
        counters["item"] += 1
        counters["caller_in_forward"].append(("__int__", sys._getframe(1).f_code.co_name))
        return orig_int(self)

    patches = [
        patch.object(torch.Tensor, "item", item_counter),
        patch.object(torch.Tensor, "tolist", tolist_counter),
        patch.object(torch.Tensor, "__int__", int_counter),
    ]

    with patches[0], patches[1], patches[2]:
        # 1. Tensor 路径桶选择 (torch.searchsorted) — 期望 0 sync
        banner("get_nearest_bucket(Tensor) — Tensor-only 路径(期望 0 sync)")
        counters.update({"item": 0, "tolist": 0, "caller_in_forward": []})
        k = torch.tensor([1, 100, 250, 5000])
        out = stab.get_nearest_bucket(k)
        if not check(
            counters["item"] == 0 and counters["tolist"] == 0,
            f".item()={counters['item']}, .tolist()={counters['tolist']} (期望 0)",
        ):
            failures += 1
        print(f"    output: {out.tolist()}")

        # 2. pad_to_bucket fast path (max_len 提供 + K == bucket) — 1 sync (单点 .item)
        banner("pad_to_bucket(max_len=tensor(128), K=128) — fast path (新契约:1 .item, 0 tolist)")
        counters.update({"item": 0, "tolist": 0, "caller_in_forward": []})
        B, K, D = 2, 128, 64
        tokens = torch.randn(B, K, D)
        levels = torch.ones(B, K, dtype=torch.long)
        lengths = torch.tensor([128, 128])
        # 4-tuple 返回 (tokens_p, levels_p, lengths, attn_mask)
        t_out, l_out, ln_out, m_out = stab.pad_to_bucket(
            tokens, levels, lengths, max_len=torch.tensor(128)
        )
        print(f"    .item()={counters['item']}, .tolist()={counters['tolist']}")
        if not check(
            counters["item"] == 1 and counters["tolist"] == 0,
            f"fast path 单点 .item() 契约; 实际 .item()={counters['item']}, .tolist()={counters['tolist']}",
        ):
            failures += 1

        # 3. pad_to_bucket slow path — 1 次 .item() (bucket_int 提取),0 tolist
        banner("pad_to_bucket(K=100, lengths=[50,80]) — slow path (期望 1 .item, 0 tolist)")
        counters.update({"item": 0, "tolist": 0, "caller_in_forward": []})
        lengths2 = torch.tensor([50, 80])
        # K=100, default k = max(lengths.max()=80, K=100) = 100, bucket=128
        t_out2, l_out2, ln_out2, m_out2 = stab.pad_to_bucket(
            torch.randn(2, 100, 16), torch.ones(2, 100, dtype=torch.long), lengths2
        )
        print(f"    .item()={counters['item']}, .tolist()={counters['tolist']}")
        if not check(
            counters["item"] == 1,
            f"slow path 1 次 .item() (bucket.item 用于内存分配); 实际 .item()={counters['item']}",
        ):
            failures += 1
        if not check(
            counters["tolist"] == 0,
            f"slow path 0 tolist (searchsorted 替代 tolist 路径); 实际 .tolist()={counters['tolist']}",
        ):
            failures += 1

        # 4. pad_coordinates — 1 次 .item() (内存分配),0 tolist
        banner("pad_coordinates(coords, levels, k_bucket=tensor(8))(期望 1 .item, 0 tolist)")
        counters.update({"item": 0, "tolist": 0, "caller_in_forward": []})
        coords = torch.tensor([[[1, 2], [3, 4], [5, 6]]])
        c_out, lv_out = stab.pad_coordinates(
            coords, torch.tensor([[1, 2, 3]]), k_bucket=torch.tensor(8)
        )
        print(f"    .item()={counters['item']}, .tolist()={counters['tolist']}")
        if not check(
            counters["item"] == 1 and counters["tolist"] == 0,
            f"pad_coordinates: .item()={counters['item']}, .tolist()={counters['tolist']} (期望 1, 0)",
        ):
            failures += 1

        # 5. extra_repr — debug-only,允许 tolist
        banner("repr(stab) — 触发 extra_repr(允许 .tolist())")
        counters.update({"item": 0, "tolist": 0, "caller_in_forward": []})
        _ = repr(stab)
        if not check(
            all(c == "extra_repr" for _, c in counters["caller_in_forward"]),
            f"所有调用均在 extra_repr:calls={counters['caller_in_forward']}",
        ):
            failures += 1
        print(f"    .tolist()={counters['tolist']}, .item()={counters['item']}(debug-only)")

    # Source review — 排除 docstring 内的字符串
    banner("Source review: 排除 docstring 后源码无 hot-path .item()/.tolist()")
    src_get = inspect.getsource(stab.get_nearest_bucket)
    src_get_lines = src_get.splitlines()
    in_docstring = False
    code_lines_get = []
    for line in src_get_lines:
        if '"""' in line:
            in_docstring = not in_docstring
            continue
        if not in_docstring:
            code_lines_get.append(line)
    code_only_get = "\n".join(code_lines_get)
    if not check(
        ".item(" not in code_only_get and ".tolist(" not in code_only_get,
        "get_nearest_bucket code body(去除 docstring)无 .item/.tolist",
    ):
        failures += 1

    src_pad = inspect.getsource(stab.pad_to_bucket)
    # 源码全文(含 docstring)中 .item( 出现次数允许包含 docstring 内的提及;
    # 真实运行时次数由上面 fast/slow path 测试保证 == 1
    item_count = src_pad.count(".item(")
    tolist_count = src_pad.count(".tolist(")
    if not check(
        item_count >= 1 and tolist_count == 0,
        f"pad_to_bucket 源码含 .item() (含 docstring 提及); 实际 .item()={item_count}, .tolist()={tolist_count} (运行时由 counters 保证 == 1)",
    ):
        failures += 1

    src_coords = inspect.getsource(stab.pad_coordinates)
    src_coords_lines = src_coords.splitlines()
    in_docstring = False
    code_lines_coords = []
    for line in src_coords_lines:
        if '"""' in line:
            in_docstring = not in_docstring
            continue
        if not in_docstring:
            code_lines_coords.append(line)
    code_only_coords = "\n".join(code_lines_coords)
    item_count_c = code_only_coords.count(".item(")
    tolist_count_c = code_only_coords.count(".tolist(")
    if not check(
        item_count_c == 1 and tolist_count_c == 0,
        f"pad_coordinates code body: .item()={item_count_c}(期望 1), .tolist()={tolist_count_c}(期望 0)",
    ):
        failures += 1

    print()
    if failures == 0:
        print("RESULT: PASS")
        return 0
    print(f"RESULT: FAIL ({failures} failures)")
    return 1


if __name__ == "__main__":
    sys.exit(main())