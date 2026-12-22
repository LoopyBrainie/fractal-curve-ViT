"""公共入口导出已迁移的分类模型。

文档要求训练器从包入口读取 FractalCurveViT，而不是从占位脚本打印问候。
导出的类必须就是模型实现，TrainingStats 必须带文档列出的字段。
"""

from __future__ import annotations

import fractal_curve_vit
from fractal_curve_vit.models.fractal_vit import FractalCurveViT, TrainingStats


def test_package_exports_the_model_not_a_placeholder() -> None:
    assert fractal_curve_vit.FractalCurveViT is FractalCurveViT
    assert not hasattr(fractal_curve_vit, "main")


def test_training_stats_has_documented_fields() -> None:
    fields = set(TrainingStats.__dataclass_fields__)
    assert {
        "logits",
        "num_tokens",
        "depth_used",
        "depth_distribution",
        "features",
        "transformer_tokens",
        "shared_features",
        "auxiliary_outputs",
    } <= fields
