"""Three-Tier Variable Contract 自动化架构门禁（Gate 1 / Gate 3 / Gate 4）。"""

from __future__ import annotations

import ast
import inspect
from dataclasses import MISSING, fields
from pathlib import Path

import pytest

from fractal_curve_vit.core.constants import (
    CAND_MAX_LEVEL_LIMIT,
    CAND_MAX_LEVEL_OVERRIDE_LIMIT,
    CAND_MIN_LEVEL_DEFAULT,
    K_DEFAULT_CAP,
    ROPE_DEFAULT_GRID_SCALE,
)
from fractal_curve_vit.core.contract import (
    FractalViTConfig,
    derive_static_spec,
    fractal_vit_config,
    vit_baseline_config,
)

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "fractal_curve_vit"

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

_FORBIDDEN_SINK_LITERALS = frozenset(
    {-1e4, 1e4, 1e-6, 1e-8, 1e-12, 1e-4, 2048.0, 8192}
)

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
    ]
    violations: list[str] = []
    for name, params in targets:
        bad = sorted(params & _FORBIDDEN_INIT_PARAMS)
        if bad:
            violations.append(f"{name} exposes forbidden params: {bad}")
    assert not violations, "Gate 1 violations:\n" + "\n".join(violations)


def test_gate3_ssot_no_upper_constants_outside_constants_py() -> None:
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
    assert 1 <= CAND_MIN_LEVEL_DEFAULT <= CAND_MAX_LEVEL_LIMIT <= CAND_MAX_LEVEL_OVERRIDE_LIMIT


def test_gate3_no_safety_sink_magic_numbers_outside_constants() -> None:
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
    override_fields = [f for f in fields(FractalViTConfig) if f.name.startswith("override_")]
    assert len(override_fields) == 5
    for f in override_fields:
        assert f.default is None, f"{f.name} must default to None, got {f.default!r}"
        assert f.default_factory is MISSING, f"{f.name} must not define default_factory"

    base = dict(dim=64, heads=2, dim_head=32, num_classes=10, depth=1)

    invalid_cases = [
        {"base_patch_size": 3},
        {"base_patch_size": 32},
        {"dim": 0},
        {"channels": 0},
        {"depth": -1},
        {"dropout": 1.0},
        {"drop_path_rate": 1.0},
        {"pool": "weighted"},
        {"pool": "mean"},
        {"ffn_type": "invalid"},
        {"rope_phys_ratio": -0.1},
        {"rope_phys_ratio": 1.2},
        {"splitter_type": "entmax"},
        {"dim_head": 14, "rope_phys_ratio": 1.0},
        {"dim_head": 18, "rope_phys_ratio": 0.5},
        {"dim_head": 20, "rope_phys_ratio": 0.0},
        {"override_mlp_dim": 0},
        {"override_mlp_dim": 100},
        {"override_num_tokens_k": 2},
        {"override_num_tokens_k": 5},  # (K-4)%3 != 0
        {"override_num_tokens_k": 99999},
        {"override_cand_max_level": 0},
        {"override_cand_max_level": 6},
        {"override_uniform_grid_level": 2},
        {"override_rope_grid_scale": 0.0},
        {"override_rope_grid_scale": -4.0},
        {"override_rope_grid_scale": float("nan")},
        {"override_rope_grid_scale": float("inf")},
        {"splitter_type": "uniform", "override_num_tokens_k": 16},
        {"splitter_type": "uniform", "override_cand_max_level": 3},
        {"splitter_type": "uniform", "override_uniform_grid_level": 0},
        {"splitter_type": "uniform", "override_uniform_grid_level": 6},
    ]
    for bad in invalid_cases:
        params = dict(base)
        params.update(bad)
        with pytest.raises(ValueError):
            FractalViTConfig(**params)

    sw = derive_static_spec(FractalViTConfig(**base, ffn_type="swiglu"))
    ge = derive_static_spec(FractalViTConfig(**base, ffn_type="gelu"))
    assert sw.mlp_dim == 192
    assert ge.mlp_dim == 256
    assert sw.static_k == K_DEFAULT_CAP == 64
    assert sw.m_budget == 20
    assert sw.l_active == CAND_MAX_LEVEL_LIMIT == 4
    assert sw.rope_grid_scale == ROPE_DEFAULT_GRID_SCALE == 16.0
    assert sw.num_internal_cap == 84
    assert sw.use_attn_measure_bias is False

    # pool="measure" auto-derives use_attn_measure_bias=True when None; explicit bool respected
    ms_auto = derive_static_spec(FractalViTConfig(**base, pool="measure"))
    assert ms_auto.use_attn_measure_bias is True
    ms_off = derive_static_spec(FractalViTConfig(**base, pool="measure", use_attn_measure_bias=False))
    assert ms_off.use_attn_measure_bias is False
    cls_on = derive_static_spec(FractalViTConfig(**base, pool="cls", use_attn_measure_bias=True))
    assert cls_on.use_attn_measure_bias is True

    # override_cand_max_level=5 allowed & rope_grid_scale stays decoupled at 16.0
    lv5 = derive_static_spec(
        FractalViTConfig(dim=80, heads=2, dim_head=40, num_classes=10, depth=1, override_cand_max_level=5)
    )
    assert lv5.cand_max_capacity == 5
    assert lv5.l_active == 5
    assert lv5.num_candidates_cap == 1364
    assert lv5.rope_grid_scale == ROPE_DEFAULT_GRID_SCALE == 16.0

    # L=5 with dim_head=64 and rope_phys_ratio=0.375 passes C4 (phys=24, topo=40)
    lv5_c4 = derive_static_spec(
        FractalViTConfig(
            dim=192,
            heads=3,
            dim_head=64,
            num_classes=10,
            depth=1,
            rope_phys_ratio=0.375,
            override_cand_max_level=5,
        )
    )
    assert lv5_c4.phys_dim == 24
    assert lv5_c4.topo_dim == 40
    assert lv5_c4.dim_per_subspace == 8
    assert lv5_c4.rope_grid_scale == ROPE_DEFAULT_GRID_SCALE == 16.0

    # Explicit override_rope_grid_scale accepted and propagated
    gs_custom = derive_static_spec(FractalViTConfig(**base, override_rope_grid_scale=32.0))
    assert gs_custom.rope_grid_scale == 32.0

    # uniform baseline defaults to rope_phys_ratio=1.0 and shares rope_grid_scale=16.0
    un = derive_static_spec(vit_baseline_config(**base, override_uniform_grid_level=3))
    assert un.static_k == 64
    assert un.m_budget == 20
    assert un.uniform_grid_level == 3
    assert un.phys_dim == 32
    assert un.topo_dim == 0
    assert un.rope_grid_scale == ROPE_DEFAULT_GRID_SCALE == 16.0
    assert un.use_attn_measure_bias is False

    fr = derive_static_spec(fractal_vit_config(**base, override_num_tokens_k=4))
    assert fr.static_k == 4
    assert fr.m_budget == 0
    assert fr.rope_grid_scale == ROPE_DEFAULT_GRID_SCALE == 16.0
