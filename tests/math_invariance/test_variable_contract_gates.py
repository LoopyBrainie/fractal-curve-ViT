"""Three-Tier Variable Contract 自动化架构门禁（Gate 1 / Gate 3 / Gate 4）。

注：Gate 2（静态容量与运行态深度分离 + 多分辨率 torch.compile 零图断裂与零重编译）
由 ``tests/math_invariance/test_multires_contract_v3.py`` 承载。
"""

from __future__ import annotations

import ast
import inspect
from dataclasses import MISSING, fields
from pathlib import Path

import pytest

from fractal_curve_vit.core.constants import (
    CAND_MAX_LEVEL_LIMIT,
    CAND_MIN_LEVEL_DEFAULT,
    K_MAX_HARD_LIMIT,
    MAX_LEVEL_CAPACITY,
    SHAPE_HIGH_FREQ_BUCKETS,
)
from fractal_curve_vit.core.contract import (
    FractalViTConfig,
    derive_static_spec,
    fractal_vit_config,
    vit_baseline_config,
)

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "fractal_curve_vit"

# Gate 1 禁止暴露在核心入口/子模块构造签名中的 T2 / T3 参数
_FORBIDDEN_INIT_PARAMS = frozenset(
    {
        "max_level",
        "max_depth",
        "num_levels",
        "grid_size",
        "num_patches",
        "image_size",
        "img_size",
        "cand_min_level",
        "cand_max_level",
        "uniform_grid_level",
        "mlp_dim",
        "num_tokens_k",
        "macro_ratio",
        "macro_base",
        "phys_ratio",
        "grid_sample_size",
    }
)

# Gate 3 高危数值安全汇点禁写字面量（带 ast.UnaryOp(USub) 折叠匹配）
_FORBIDDEN_SINK_LITERALS = frozenset(
    {-1e4, 1e4, 1e-6, 1e-8, 1e-12, 1e-4, 2048.0, 8192}
)

# 语义汇点调用名（仅检查传入这些高危汇点的实参字面量）
_SAFETY_SINK_CALLS = frozenset(
    {"where", "masked_fill", "clamp", "GradScaler", "normal_", "full_like"}
)


def _fold_numeric(node: ast.AST) -> int | float | None:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) in (int, float)
    ):
        return -node.operand.value
    return None


def _call_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def test_gate1_entrypoints_forbid_t2_and_t3_params() -> None:
    """Gate 1: 反射校验 12 个核心入口与子模块构造签名不包含禁止暴露参数。"""
    from fractal_curve_vit.models.fractal_path import OrientationExtractor
    from fractal_curve_vit.models.fractal_rope import DirectionAwareSubspacedRoPE
    from fractal_curve_vit.models.fractal_vit import FractalCurveViT
    from fractal_curve_vit.models.manifold_attention import ManifoldNativeAttention
    from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed
    from fractal_curve_vit.models.quadtree_candidates import (
        QuadtreeCandidateGrid,
        UniformGridGenerator,
    )
    from fractal_curve_vit.models.swiglu import AdaptiveFractalFeedForward
    from fractal_curve_vit.models.transformer_block import FractalTransformerBlock

    targets = [
        ("FractalViTConfig", {f.name for f in fields(FractalViTConfig)}),
        ("FractalCurveViT.__init__", set(inspect.signature(FractalCurveViT.__init__).parameters)),
        ("fractal_vit_config", set(inspect.signature(fractal_vit_config).parameters)),
        ("vit_baseline_config", set(inspect.signature(vit_baseline_config).parameters)),
        ("HilbertNativePatchEmbed.__init__", set(inspect.signature(HilbertNativePatchEmbed.__init__).parameters)),
        ("AdaptiveFractalFeedForward.__init__", set(inspect.signature(AdaptiveFractalFeedForward.__init__).parameters)),
        ("FractalTransformerBlock.__init__", set(inspect.signature(FractalTransformerBlock.__init__).parameters)),
        ("ManifoldNativeAttention.__init__", set(inspect.signature(ManifoldNativeAttention.__init__).parameters)),
        ("DirectionAwareSubspacedRoPE.__init__", set(inspect.signature(DirectionAwareSubspacedRoPE.__init__).parameters)),
        ("QuadtreeCandidateGrid.__init__", set(inspect.signature(QuadtreeCandidateGrid.__init__).parameters)),
        ("UniformGridGenerator.__init__", set(inspect.signature(UniformGridGenerator.__init__).parameters)),
        ("OrientationExtractor.__init__", set(inspect.signature(OrientationExtractor.__init__).parameters)),
    ]
    violations: list[str] = []
    for name, params in targets:
        bad = sorted(params & _FORBIDDEN_INIT_PARAMS)
        if bad:
            violations.append(f"{name} exposes forbidden params: {bad}")
    assert not violations, "Gate 1 violations:\n" + "\n".join(violations)


def test_gate3_ssot_no_upper_constants_outside_constants_py() -> None:
    """Gate 3: 禁止在 core/constants.py 外定义模块级或类级全大写常量。"""
    violations: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(_SRC_ROOT).as_posix()
        if rel == "core/constants.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef)):
                for stmt in node.body:
                    target_name: str | None = None
                    if (
                        isinstance(stmt, ast.Assign)
                        and len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], ast.Name)
                    ):
                        target_name = stmt.targets[0].id
                    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                        target_name = stmt.target.id
                    if (
                        target_name
                        and target_name.isupper()
                        and not target_name.startswith("_")
                        and target_name != "__all__"
                    ):
                        violations.append(
                            f"{rel}:{stmt.lineno} defines constant {target_name} outside core/constants.py"
                        )
    assert not violations, "Gate 3 SSOT violations:\n" + "\n".join(violations)


def test_gate3_constants_py_all_final_and_coherent() -> None:
    """Gate 3: core/constants.py 全部公开常量标注 Final[...]，且容量/桶边界自洽。"""
    const_path = _SRC_ROOT / "core/constants.py"
    tree = ast.parse(const_path.read_text(encoding="utf-8"))
    violations: list[str] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for t in stmt.targets:
                if isinstance(t, ast.Name) and t.id.isupper():
                    violations.append(f"core/constants.py:{stmt.lineno} {t.id} missing Final annotation")
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id.isupper()
        ):
            ann = ast.unparse(stmt.annotation)
            if not ann.startswith("Final["):
                violations.append(
                    f"core/constants.py:{stmt.lineno} {stmt.target.id}: {ann} must be Final[...]"
                )
    assert not violations, "Gate 3 Final annotation violations:\n" + "\n".join(violations)
    assert max(SHAPE_HIGH_FREQ_BUCKETS) == K_MAX_HARD_LIMIT
    assert 1 <= CAND_MIN_LEVEL_DEFAULT <= CAND_MAX_LEVEL_LIMIT <= MAX_LEVEL_CAPACITY


def test_gate3_no_safety_sink_magic_numbers_outside_constants() -> None:
    """Gate 3: AST 语义汇点扫描（支持 UnaryOp(USub) 负数折叠）。"""
    violations: list[str] = []
    for path in sorted(_SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(_SRC_ROOT).as_posix()
        if rel == "core/constants.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            cname = _call_name(node)
            if cname not in _SAFETY_SINK_CALLS:
                continue
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                val = _fold_numeric(arg)
                if val is not None and val in _FORBIDDEN_SINK_LITERALS:
                    violations.append(f"{rel}:{node.lineno} {cname}(...) uses magic literal {val!r}")
    assert not violations, "Gate 3 safety-sink magic literal violations:\n" + "\n".join(violations)


def test_gate4_overrides_default_none_and_enforce_boundaries() -> None:
    """Gate 4: 所有 override_* 默认 None 且无 default_factory；越界/错配必抛 ValueError。"""
    override_fields = [f for f in fields(FractalViTConfig) if f.name.startswith("override_")]
    assert len(override_fields) == 4
    for f in override_fields:
        assert f.default is None, f"{f.name} must default to None, got {f.default!r}"
        assert f.default_factory is MISSING, f"{f.name} must not define default_factory"

    base = dict(dim=64, heads=2, dim_head=32, num_classes=10, depth=1)

    invalid_cases = [
        {"base_patch_size": 3},              # 非 2 的幂
        {"base_patch_size": 32},             # > HMFT_MIN_IMAGE_SIZE // 2
        {"dim": 0},
        {"channels": 0},
        {"conv_layers": 0},
        {"depth": -1},
        {"dropout": 1.0},
        {"drop_path_rate": 1.0},
        {"pool": "invalid"},
        {"ffn_type": "invalid"},
        {"rope_mode": "invalid"},
        {"splitter_type": "invalid"},
        {"dim_head": 14, "rope_mode": "axial_2d"},
        {"dim_head": 18, "rope_mode": "dual"},
        {"dim_head": 20, "rope_mode": "fractal"},
        {"dim": 32, "heads": 1, "dim_head": 32, "use_embed_rope": True},  # 24 % 12 == 0 valid
        {"dim": 20, "heads": 1, "dim_head": 32, "use_embed_rope": True},  # 15 % 12 != 0
        {"override_mlp_dim": 0},
        {"override_mlp_dim": 100},           # SwiGLU 非 64 对齐
        {"override_num_tokens_k": 2},        # < K_MIN_HARD_LIMIT
        {"override_num_tokens_k": 99999},    # > num_candidates_cap
        {"override_cand_max_level": 0},
        {"override_cand_max_level": 5},      # > CAND_MAX_LEVEL_LIMIT
        {"override_uniform_grid_level": 2},  # h1ss 禁止
        {"splitter_type": "entmax", "override_uniform_grid_level": 2},
        {"splitter_type": "uniform", "override_num_tokens_k": 16},
        {"splitter_type": "uniform", "override_cand_max_level": 3},
        {"splitter_type": "uniform", "override_uniform_grid_level": 0},
        {"splitter_type": "uniform", "override_uniform_grid_level": 5},
    ]
    for bad in invalid_cases:
        if bad == {"dim": 32, "heads": 1, "dim_head": 32, "use_embed_rope": True}:
            cfg = FractalViTConfig(num_classes=10, depth=1, **bad)
            assert derive_static_spec(cfg).embed_phys_dim == 8
            continue
        params = dict(base)
        params.update(bad)
        with pytest.raises(ValueError):
            FractalViTConfig(**params)

    # 默认派生校验：SwiGLU 走 8/3 对齐 64，GELU 走 4 * dim，static_k = 64 (K_DEFAULT_CAP)
    from fractal_curve_vit.core.constants import K_DEFAULT_CAP

    sw = derive_static_spec(FractalViTConfig(**base, ffn_type="swiglu"))
    ge = derive_static_spec(FractalViTConfig(**base, ffn_type="gelu"))
    assert sw.mlp_dim == 192
    assert ge.mlp_dim == 256
    assert sw.static_k == K_DEFAULT_CAP == 64
    assert sw.rope_grid_scale == 64.0
    assert sw.level_capacity == MAX_LEVEL_CAPACITY
    assert sw.fpn_levels == 2
    # cand_range=[1, 2] 仅 2 层深度 → fpn_levels 即使 conv_layers=3 也上限为 2
    sw_span2 = derive_static_spec(
        FractalViTConfig(**base, conv_layers=3, override_cand_max_level=2)
    )
    assert sw_span2.fpn_levels == 2
    # GELU 允许非 64 倍数 override_mlp_dim
    ge_ov = derive_static_spec(FractalViTConfig(**base, ffn_type="gelu", override_mlp_dim=100))
    assert ge_ov.mlp_dim == 100
    # uniform 派生 static_k = 4^grid_lv 且 fpn_levels == 1（无死 fpn_conv）
    un = derive_static_spec(vit_baseline_config(**base, override_uniform_grid_level=3))
    assert un.static_k == 64
    assert un.uniform_grid_level == 3
    assert un.fpn_levels == 1
    # fractal_vit_config 预设
    fr = derive_static_spec(fractal_vit_config(**base, override_num_tokens_k=32))
    assert fr.static_k == 32
