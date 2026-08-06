"""L3 图完整性 — 模板测试(test_template_graph).

本文件是**样板**,演示如何为新迁移的 V2 模块编写 L3 图断裂测试。

模板用法:
1. 复制本文件 → test_<your_module>_graph.py
2. 替换 `MODULE_CLASS_FACTORY` 为该模块的实例化函数
3. 替换 `SAMPLE_INPUT_FACTORY` 为该模块的样本输入
4. 调整断言的字段名(若模块不是 nn.Module / forward 签名不同)

只要 torch 未安装,所有 test 自动 pytest.skip()。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))


# 延迟 import — 模块顶层禁止 `from fractal_curve_vit.utils...` 以免
# torch 未安装时 collection 失败(跳过而非中断)。具体见 _make_stabilizer。


# =============================================================================
# 模板常量 — 复制新文件时**唯一**需要修改的位置
# =============================================================================


def _make_stabilizer():
    """实例化 ShapeStabilizer 作为 L3 测试目标。

    在函数体内延迟 import — 必须在依赖 `torch_available` 的 fixture
    被解析后才会真正执行;torch 缺失时上游 fixture 已 pytest.skip()。
    """
    from fractal_curve_vit.utils.shape_stabilizer import ShapeStabilizer  # noqa: E402

    return ShapeStabilizer()


def _make_k_input():
    """样本输入:bucket 选择 Tensor。"""
    import torch

    return torch.tensor([100, 250, 500, 1024])


# =============================================================================
# 模板:核心 L3 断言
# =============================================================================


class TestL3GraphIntegrityShapeStabilizer:
    """L3 — ShapeStabilizer Tensor 路径零图断裂(以已迁移模块为示例)。

    当前 V2 API:
    - ShapeStabilizer.get_nearest_bucket(k: Tensor) → Tensor  # 无 _tensor 后缀
    - ShapeStabilizer.pad_to_bucket(...) → 4-tuple  # L3 重构后 fixed max_bucket 输出
    """

    def test_get_nearest_bucket_tensor_zero_break(
        self,
        dynamo_explain,
        tolerance_config,
    ) -> None:
        """桶选择 Tensor 路径:graph_break_count == 0。"""
        stabilizer = _make_stabilizer()
        k = _make_k_input()

        # V2 API: get_nearest_bucket (Tensor-only,无 _tensor 后缀)
        explanation = dynamo_explain(stabilizer.get_nearest_bucket, k)

        assert explanation.graph_break_count == tolerance_config["GRAPH_BREAK_MAX"], (
            f"graph_break_count={explanation.graph_break_count} > "
            f"{tolerance_config['GRAPH_BREAK_MAX']}; "
            f"reasons={getattr(explanation, 'graph_break_reasons', None)}"
        )

    def test_get_nearest_bucket_tensor_single_graph(
        self,
        dynamo_explain,
        tolerance_config,
    ) -> None:
        """桶选择 Tensor 路径:捕获单一 Full Graph。"""
        stabilizer = _make_stabilizer()
        k = _make_k_input()

        explanation = dynamo_explain(stabilizer.get_nearest_bucket, k)

        assert explanation.graph_count == tolerance_config["GRAPH_COUNT_EXPECTED"], (
            f"graph_count={explanation.graph_count} != "
            f"{tolerance_config['GRAPH_COUNT_EXPECTED']} (期望单一 Full Graph)"
        )


# =============================================================================
# 模板:已知"会触发图断裂"的反模式(V2 修复后必须消失)
# =============================================================================


class TestL3GraphIntegrityForbiddenPatterns:
    """L3 — 禁止图断裂反模式(以文档化形式固定契约)。

    这些测试的 target 是**反例**:V2 重构不应再产生这些图断裂。
    若 V2 forward 路径出现任何下述模式,该模块 L3 测试会失败。
    """

    def test_no_python_dict_lookup_in_tensor_path(
        self,
        dynamo_explain,
        tolerance_config,
    ) -> None:
        """Tensor 路径不应出现 Python dict[dir, q] 查找(图断裂源)。"""
        import torch

        stabilizer = _make_stabilizer()
        k = torch.tensor([100, 250])
        explanation = dynamo_explain(stabilizer.get_nearest_bucket, k)

        if hasattr(explanation, "graph_break_reasons"):
            reasons = explanation.graph_break_reasons or []
            dict_break = [r for r in reasons if "Dict" in str(r) or "dict" in str(r)]
            assert not dict_break, f"发现 dict 查找导致的图断裂: {dict_break}"

    def test_no_tolist_loop_in_tensor_path(
        self,
        dynamo_explain,
        tolerance_config,
    ) -> None:
        """Tensor 路径不应出现 `for x in tensor.tolist()` 循环。"""
        import torch

        stabilizer = _make_stabilizer()
        k = torch.tensor([100, 250])
        explanation = dynamo_explain(stabilizer.get_nearest_bucket, k)

        if hasattr(explanation, "graph_break_reasons"):
            reasons = explanation.graph_break_reasons or []
            tolist_break = [
                r for r in reasons
                if "tolist" in str(r) or "Tensor.tolist" in str(r)
            ]
            assert not tolist_break, f"发现 tolist 引发的图断裂: {tolist_break}"


# =============================================================================
# Skip 行为自检
# =============================================================================


class TestL3FixtureSanity:
    """L3 fixture 自身链路自检。"""

    def test_dynamo_explain_returns_object(self, dynamo_explain) -> None:
        """dynamo_explain 返回对象包含 graph_break_count 字段。"""
        import torch

        def _trivial(x: torch.Tensor) -> torch.Tensor:
            return x * 2

        x = torch.randn(4)
        explanation = dynamo_explain(_trivial, x)
        assert hasattr(explanation, "graph_break_count")
        assert hasattr(explanation, "graph_count")
        assert explanation.graph_break_count == 0