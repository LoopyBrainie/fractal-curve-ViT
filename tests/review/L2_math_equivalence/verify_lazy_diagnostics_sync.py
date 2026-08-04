"""运行时验证 — LazyDiagnostics 零 CPU 同步 + API parity vs V1.

执行:`python tests/review/L2_math_equivalence/verify_lazy_diagnostics_sync.py`
退出码:0 = PASS,非 0 = FAIL。
"""
from __future__ import annotations

import ast
import importlib.util
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
_V1_WORKTREE = Path(tempfile.gettempdir()) / "fractal-curve-vit-v1-baseline"


def banner(label: str) -> None:
    print(f"\n=== {label} ===")


def check(cond: bool, msg: str) -> bool:
    status = "OK" if cond else "FAIL"
    print(f"  [{status}] {msg}")
    return cond


class MockModel:
    """Mock 模型实现 _fill_lazy_diagnostics(target) 协议。"""

    def __init__(self, data: dict | None = None) -> None:
        self.fill_count = 0
        self._data = data or {"entropy": 0.5, "depth_used": 3}

    def _fill_lazy_diagnostics(self, target) -> None:
        self.fill_count += 1
        target._filled = self._data


def main() -> int:
    import torch
    from fractal_curve_vit.utils.lazy_diagnostics import LazyDiagnostics

    failures = 0

    # ---- 构造期零 CPU 同步 ----
    banner("Claim: LazyDiagnostics.__init__ 零 CPU sync")
    counters = {"item": 0, "tolist": 0, "__int__": 0}
    orig_item = torch.Tensor.item
    orig_tolist = torch.Tensor.tolist
    orig_int = torch.Tensor.__int__

    def item_counter(self, *args, **kwargs):
        counters["item"] += 1
        return orig_item(self, *args, **kwargs)

    def tolist_counter(self, *args, **kwargs):
        counters["tolist"] += 1
        return orig_tolist(self, *args, **kwargs)

    def int_counter(self):
        counters["__int__"] += 1
        return orig_int(self)

    with (
        patch.object(torch.Tensor, "item", item_counter),
        patch.object(torch.Tensor, "tolist", tolist_counter),
        patch.object(torch.Tensor, "__int__", int_counter),
    ):
        model = MockModel()
        diag = LazyDiagnostics(model)
        if not check(
            counters["item"] == 0 and counters["tolist"] == 0 and counters["__int__"] == 0,
            f"构造期 item={counters['item']}, tolist={counters['tolist']}, __int__={counters['__int__']} (期望 0)",
        ):
            failures += 1
        if not check(isinstance(diag._filled, bool), f"_filled 类型={type(diag._filled).__name__} (期望 bool)"):
            failures += 1
        if not check(diag._filled is False, "_filled == False"):
            failures += 1
        if not check(not isinstance(diag._model, torch.Tensor), "_model 非 Tensor"):
            failures += 1

    # ---- 首次访问触发填充,后续不重复 ----
    banner("Claim: 首次访问触发填充,后续访问不重复")
    model2 = MockModel()
    diag2 = LazyDiagnostics(model2)
    if not check(model2.fill_count == 0, "构造后 fill_count == 0"):
        failures += 1
    val = diag2["entropy"]
    if not check(val == 0.5 and model2.fill_count == 1, f"首次 entropy={val}, fill_count={model2.fill_count}"):
        failures += 1
    val = diag2["entropy"]
    if not check(model2.fill_count == 1, f"二次访问后 fill_count={model2.fill_count}(期望 1)"):
        failures += 1
    _ = "depth_used" in diag2
    if not check(model2.fill_count == 1, f"__contains__ 后 fill_count={model2.fill_count}(期望 1)"):
        failures += 1

    # ---- __slots__ ----
    banner("Claim: __slots__ 阻止任意属性注入")
    diag3 = LazyDiagnostics(MockModel())
    try:
        diag3.invalid_attr = "should fail"
        if not check(False, "应抛 AttributeError 但未抛"):
            failures += 1
    except AttributeError:
        if not check(True, "任意属性赋值抛 AttributeError"):
            failures += 1

    # ---- V2 API 完整性 ----
    banner("V2 API 完整性(V2 = V1 5 dunder + 4 dict 视图 API)")
    expected_v2 = {
        "__repr__", "__getitem__", "__bool__", "__contains__", "__iter__",
        "get", "keys", "values", "items",
    }
    missing = expected_v2 - set(dir(LazyDiagnostics))
    if not check(not missing, f"V2 必备 API 完整:missing={missing}"):
        failures += 1

    # ---- V1 vs V2 dunder parity(V2 是 V1 超集)----
    banner("V1 vs V2 dunder parity(用 AST 抽取 V1 类方法)")
    v1_path = _V1_WORKTREE / "src/vit_pytorch/models/fractal_vit.py"
    v1_src = v1_path.read_text(encoding="utf-8")
    v1_tree = ast.parse(v1_src)
    v1_class = next(
        (n for n in v1_tree.body if isinstance(n, ast.ClassDef) and n.name == "LazyDiagnostics"),
        None,
    )
    if v1_class is None:
        if not check(False, "V1 源码未找到 LazyDiagnostics"):
            failures += 1
    else:
        v1_methods = {m.name for m in v1_class.body if isinstance(m, ast.FunctionDef)}
        v2_methods = set(dir(LazyDiagnostics))
        # V2 应至少含 V1 全部方法(允许扩展)
        v1_subset_v2 = v1_methods <= v2_methods
        if not check(
            v1_subset_v2,
            f"V1 methods all in V2; V1-only={v1_methods - v2_methods}",
        ):
            failures += 1
        print(f"    V1 methods: {sorted(v1_methods)}")
        print(f"    V2 extras (vs V1): {sorted(v2_methods - v1_methods)}")

    # ---- 行为自检 ----
    banner("行为自检:各 dunder 委托 _ensure_filled")
    model4 = MockModel({"a": 1, "b": 2})
    diag4 = LazyDiagnostics(model4)
    if not check(bool(diag4) is True, f"bool(diag4)={bool(diag4)}"):
        failures += 1
    if not check(list(diag4.keys()) == ["a", "b"], f"keys()={list(diag4.keys())}"):
        failures += 1
    if not check(list(diag4.values()) == [1, 2], f"values()={list(diag4.values())}"):
        failures += 1
    if not check(list(diag4.items()) == [("a", 1), ("b", 2)], f"items()={list(diag4.items())}"):
        failures += 1
    if not check(list(diag4) == ["a", "b"], f"iter(diag4)={list(diag4)}"):
        failures += 1
    if not check(repr(diag4) == repr({"a": 1, "b": 2}), f"repr={repr(diag4)}"):
        failures += 1
    if not check(diag4.get("missing", -1) == -1, "get(missing, default) 透传"):
        failures += 1

    print()
    if failures == 0:
        print("RESULT: PASS")
        return 0
    print(f"RESULT: FAIL ({failures} failures)")
    return 1


if __name__ == "__main__":
    sys.exit(main())