"""架构层级单向依赖与工程硬约束 AST 门禁测试。

检查：
1. 分层单向 DAG：`core/` 不依赖 `models/`/`utils/`/`training.py`；
   `models/` 不依赖 `utils/`/`training.py`；`utils/` 不依赖 `models/`/`training.py`；
   全 `src/` 严禁反向依赖 `benchmarks/`。
2. DISCARD 模块零残留。
3. 全 `src/` 零 `@torch._dynamo.disable` 装饰器、零 `lru_cache` 调用/导入。
4. 热路径零 `.item()` / `.tolist()` 调用（仅允许显式标注的诊断/宿主边界函数）。
5. 关键 T3 常量值锁定。
"""

from __future__ import annotations

import ast
from pathlib import Path

from fractal_curve_vit.core.constants import (
    ATTN_TAU_MAX,
    CAND_MAX_LEVEL_LIMIT,
    DEFAULT_MAX_GRAD_NORM,
    DEFAULT_WEIGHT_DECAY,
    EPS,
    HMFT_K_HARD_GLOBAL_POOL,
    MEASURE_HOMOTOPY_END,
    ROPE_CARTESIAN_THETA,
    SPLITTER_TEMP_END,
    SPLITTER_TEMP_START,
    TEMPERATURE_MIN,
    TREE_DP_TAU,
)

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "fractal_curve_vit"

_FORBIDDEN_SYMBOLS = (
    "ConditionalLayerNorm",
    "AdaptiveLayerNorm",
    "ScaleAwareNorm",
    "dual_path",
    "DualPath",
    "TrainingStatsV2",
)

# 显式允许 host sync 的诊断/宿主边界函数：(相对路径, 函数名)
_ALLOWED_SYNC_FUNCS = {
    ("utils/nan_guard.py", "is_healthy"),
    ("training.py", "train_step"),
    ("training.py", "eval_step"),
    ("training.py", "extract_model_telemetry"),
    ("training.py", "load_state_dict"),
    ("training.py", "_compute_hard_pairwise_iou"),
    ("training.py", "_compute_depth_stratified_spatial_kl"),
}


def _iter_py_files():
    return sorted(_SRC_ROOT.rglob("*.py"))


def _imports_in(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
    return found


def test_layer_dependency_dag() -> None:
    violations: list[str] = []
    for path in _iter_py_files():
        rel = path.relative_to(_SRC_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        imports = _imports_in(tree)
        for mod in imports:
            if mod == "benchmarks" or mod.startswith("benchmarks."):
                violations.append(f"{rel} reverse-imports {mod}")
        if rel.startswith("core/"):
            forbidden = ("fractal_curve_vit.models", "fractal_curve_vit.utils", "fractal_curve_vit.training")
        elif rel.startswith("models/"):
            forbidden = ("fractal_curve_vit.utils", "fractal_curve_vit.training")
        elif rel.startswith("utils/"):
            forbidden = ("fractal_curve_vit.models", "fractal_curve_vit.training")
        else:
            continue
        for mod in imports:
            if mod.startswith(forbidden):
                violations.append(f"{rel} imports {mod}")
    assert not violations, "Layer DAG violations:\n" + "\n".join(violations)


def test_discarded_modules_absent() -> None:
    hits: list[str] = []
    for path in _iter_py_files():
        text = path.read_text(encoding="utf-8")
        for sym in _FORBIDDEN_SYMBOLS:
            if sym in text:
                hits.append(f"{path.relative_to(_SRC_ROOT)} mentions {sym}")
    assert not hits, "DISCARD references found:\n" + "\n".join(hits)


def test_no_dynamo_disable_or_lru_cache_in_ast() -> None:
    violations: list[str] = []
    for path in _iter_py_files():
        rel = path.relative_to(_SRC_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "disable":
                if isinstance(node.value, ast.Attribute) and node.value.attr == "_dynamo":
                    violations.append(f"{rel}:{node.lineno} uses _dynamo.disable")
            if isinstance(node, ast.Name) and node.id == "lru_cache":
                violations.append(f"{rel}:{node.lineno} references lru_cache")
            if isinstance(node, ast.Attribute) and node.attr == "lru_cache":
                violations.append(f"{rel}:{node.lineno} uses .lru_cache")
    assert not violations, "Dynamo/cache violations:\n" + "\n".join(violations)


def test_no_hot_path_item_or_tolist_in_ast() -> None:
    violations: list[str] = []
    for path in _iter_py_files():
        rel = path.relative_to(_SRC_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)

        def visit(node: ast.AST, func_name: str | None) -> None:
            current = node.name if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else func_name
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ("item", "tolist"):
                    if (rel, current) not in _ALLOWED_SYNC_FUNCS:
                        violations.append(f"{rel}:{node.lineno} in {current}: .{node.func.attr}()")
            for child in ast.iter_child_nodes(node):
                visit(child, current)

        visit(tree, None)
    assert not violations, "Hot-path host sync violations:\n" + "\n".join(violations)


def test_invariant_constants_locked() -> None:
    assert HMFT_K_HARD_GLOBAL_POOL == 8
    assert CAND_MAX_LEVEL_LIMIT == 4
    assert TREE_DP_TAU == 0.25
    assert SPLITTER_TEMP_START == 1.0
    assert SPLITTER_TEMP_END == 0.3
    assert TEMPERATURE_MIN == 0.3
    assert MEASURE_HOMOTOPY_END == 0.30
    assert ATTN_TAU_MAX == 12.5
    assert ROPE_CARTESIAN_THETA == 100.0
    assert DEFAULT_WEIGHT_DECAY == 0.05
    assert DEFAULT_MAX_GRAD_NORM == 1.0
    assert EPS == 1e-6
