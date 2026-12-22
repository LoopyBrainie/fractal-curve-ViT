"""分形深度命名规范（彻底敲定）。

约定：
    max_level : 图像分形深度（四叉树最大细分层级 / 路径长度 L），配置/模型属性。
    depths    : per-token 分形深度（每个 token 实际所在深度）。
    depth     : transformer 网络层数（block 数），与分形深度是不同概念。

分形深度的规范属性一律用 max_level，不用 max_depth。
"""

from __future__ import annotations

import inspect

from fractal_curve_vit.core.constants import quadtree_node_count
from fractal_curve_vit.core.levels_info import LevelsInfo
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed


def test_quadtree_node_count_uses_max_level_keyword() -> None:
    params = inspect.signature(quadtree_node_count).parameters
    assert "max_level" in params
    assert "max_depth" not in params
    assert quadtree_node_count(max_level=4) == 341


def test_levels_info_field_is_max_level() -> None:
    assert "max_level" in LevelsInfo.__dataclass_fields__
    assert "max_depth" not in LevelsInfo.__dataclass_fields__


def test_patch_embed_and_model_use_max_level_for_fractal_depth() -> None:
    embed_params = inspect.signature(HilbertNativePatchEmbed.__init__).parameters
    model_params = inspect.signature(FractalCurveViT.__init__).parameters
    assert "max_level" in embed_params
    assert "max_level" in model_params
    assert "max_depth" not in embed_params
    assert "max_depth" not in model_params
    # transformer 网络层数仍叫 depth，与分形 max_level 区分。
    assert "depth" in model_params


def test_no_max_depth_in_fractal_api_source() -> None:
    import fractal_curve_vit.core.constants as constants
    import fractal_curve_vit.core.levels_info as levels_info
    import fractal_curve_vit.models.fractal_path as fractal_path

    for module in (constants, levels_info, fractal_path):
        src = inspect.getsource(module)
        assert "max_depth" not in src, f"{module.__name__} 仍含 max_depth"
