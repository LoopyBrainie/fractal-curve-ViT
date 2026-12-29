"""公共 API 契约测试（7 阶段重构版）。"""

from __future__ import annotations

from dataclasses import fields

from fractal_curve_vit import (
    FractalCurveViT,
    FractalViTConfig,
    TrainingStats,
    fractal_vit_config,
    vit_baseline_config,
)


def test_training_stats_has_documented_fields() -> None:
    names = {f.name for f in fields(TrainingStats)}
    assert names == {
        "logits",
        "num_tokens",
        "depth_used",
        "features",
        "transformer_tokens",
        "selected_depths",
        "is_split",
        "sigma_between",
        "p_split",
        "pool_weights",
    }


def test_public_exports_and_presets() -> None:
    assert FractalCurveViT is not None
    assert FractalViTConfig is not None
    f_cfg = fractal_vit_config(dim=64, heads=2, dim_head=32, num_classes=10, depth=2)
    b_cfg = vit_baseline_config(dim=64, heads=2, dim_head=32, num_classes=10, depth=2)
    assert f_cfg.splitter_type == "h1ss"
    assert f_cfg.rope_phys_ratio == 0.50
    assert b_cfg.splitter_type == "uniform"
    assert b_cfg.rope_phys_ratio == 1.0
