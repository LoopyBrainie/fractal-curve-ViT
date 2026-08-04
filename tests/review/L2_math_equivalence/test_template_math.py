"""L2 数学等价性 — 模板测试(test_template_math).

本文件是**样板**(template),演示如何为新迁移的 V2 模块编写 L2 测试。

实际新增模块时,请:
1. 复制本文件 → test_<your_module>.py
2. 修改 MODULE_DOTTED_PATH 常量
3. 删除与本模块无关的 test_* 方法
4. 替换 forward 调用为该模块的实际 API

只要 V1 oracle 与 V2 module 任一缺失,所有 test 自动 pytest.skip(),
不会因 V2 重建尚未完成而失败。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# 让 src/ 可被 import(与既有 L1 测试惯例一致)
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from tests.review.L2_math_equivalence.conftest import (  # noqa: E402
    assert_outputs_close,
    bf16_wrap_inputs,
)


# =============================================================================
# 模板常量 — 复制新文件时**唯一**需要修改的位置
# =============================================================================

MODULE_DOTTED_PATH: str = "core.shape_stabilizer"
"""模块相对路径(不含 `fractal_curve_vit.` 前缀)。

fixture 会自动加上 V2 包名前缀;V1 包名前缀是 `vit_pytorch.`。
"""


# =============================================================================
# 模板:基础纯函数等价性(无 Tensor forward)
# =============================================================================


class TestL2MathEquivalenceShapeStabilizer:
    """L2 — ShapeStabilizer(已迁移)作为示例。

    本类展示三个 pattern:
    - 纯函数 / Tensor-only 输入的 FP32 等价
    - nn.Module forward 的 BF16 等价
    - 桶选择(Python int)的确定一致性
    """

    def test_quadtree_node_count_fp32_equivalence(
        self,
        v1_v2_module_pair,
        tolerance_config,
    ) -> None:
        """纯函数 FP32 等价:V2 与 V1 quadtree_node_count(纯 int) 一致。"""
        v1_mod, v2_mod = v1_v2_module_pair(MODULE_DOTTED_PATH)
        # 纯函数,无 forward 输入;直接比较返回值
        for depth in (0, 1, 4, 8):
            v1_result = v1_mod.quadtree_node_count(depth)
            v2_result = v2_mod.quadtree_node_count(depth)
            assert v2_result == v1_result, (
                f"depth={depth}: v2={v2_result} != v1={v1_result}"
            )

    def test_get_nearest_bucket_fp32_tensor_equivalence(
        self,
        v1_v2_module_pair,
        fp32_seed: int,
        tolerance_config,
    ) -> None:
        """Tensor 输入 FP32 等价:桶选择 Tensor 路径 V2/V1 一致。"""
        import torch

        v1_mod, v2_mod = v1_v2_module_pair(MODULE_DOTTED_PATH)

        v1_stab = v1_mod.ShapeStabilizer()
        v2_stab = v2_mod.ShapeStabilizer()

        gen = torch.Generator().manual_seed(fp32_seed)
        k = torch.randint(1, 4096, (8,), generator=gen)

        # V1 可能只有 Python int 路径(get_nearest_bucket);V2 增加 Tensor 路径
        # 这里只比对 Python int 路径
        v1_buckets = [v1_stab.get_nearest_bucket(int(x)) for x in k.tolist()]
        v2_buckets = [v2_stab.get_nearest_bucket(int(x)) for x in k.tolist()]

        assert v2_buckets == v1_buckets, (
            f"V2={v2_buckets} != V1={v1_buckets}"
        )

    def test_get_nearest_bucket_bf16_equivalence(
        self,
        v1_v2_module_pair,
        bf16_seed: int,
        tolerance_config,
    ) -> None:
        """BF16 等价:桶选择 Tensor 路径(输入转 BF16)。"""
        import torch

        v1_mod, v2_mod = v1_v2_module_pair(MODULE_DOTTED_PATH)

        v1_stab = v1_mod.ShapeStabilizer()
        v2_stab = v2_mod.ShapeStabilizer()

        gen = torch.Generator().manual_seed(bf16_seed)
        k = torch.randint(1, 4096, (8,), generator=gen)

        # BF16 forward: 把输入转 BF16(CPU 路径)
        # GPU 路径请在测试代码内用 torch.autocast context manager
        k_bf16 = k.to(torch.bfloat16)
        v1_out = torch.tensor(
            [v1_stab.get_nearest_bucket(int(x)) for x in k_bf16.tolist()],
            dtype=torch.bfloat16,
        )
        # V2 API: get_nearest_bucket(Tensor) -> Tensor
        v2_out = torch.tensor(
            [v2_stab.get_nearest_bucket(torch.tensor(int(x))).item() for x in k_bf16.tolist()],
            dtype=torch.bfloat16,
        )

        # 桶选择是离散整数映射,误差应为 0(但用 BF16 容忍以防 V2 改实现)
        assert_outputs_close(v1_out, v2_out, dtype="bf16", tolerance_config=tolerance_config)


# =============================================================================
# 模板:典型 nn.Module forward 路径(V2 完整 forward + V1 oracle)
# =============================================================================


class TestL2MathEquivalenceHilbertTopologyLUT:
    """L2 — HilbertTopologyLUT:静态表 buffer 等价性。

    本类演示对 nn.Module buffer 数值等价的断言。
    """

    def test_hilbert_lut_buffers_equivalent(
        self,
        v1_v2_module_pair,
        tolerance_config,
    ) -> None:
        """V2 HilbertTopologyLUT 与 V1 (若有) buffer 数值一致。"""
        import torch

        v1_mod, v2_mod = v1_v2_module_pair("core.constants")

        v2_lut = v2_mod.HilbertTopologyLUT()

        if not hasattr(v1_mod, "HilbertTopologyLUT"):
            pytest.skip(
                "V1 baseline does not expose HilbertTopologyLUT "
                "(V2 introduced it during refactor)"
            )

        v1_lut = v1_mod.HilbertTopologyLUT()

        torch.testing.assert_close(
            v2_lut.next_dir_table.float(),
            v1_lut.next_dir_table.float(),
            atol=tolerance_config["FP32_ATOL"],
            rtol=tolerance_config["FP32_RTOL"],
        )
        torch.testing.assert_close(
            v2_lut.geom_map_table.float(),
            v1_lut.geom_map_table.float(),
            atol=tolerance_config["FP32_ATOL"],
            rtol=tolerance_config["FP32_RTOL"],
        )


# =============================================================================
# Skip 行为自检(确保 fixture 链路通畅)
# =============================================================================


class TestL2FixtureSanity:
    """L2 fixture 自身链路自检。

    这些测试不应失败 — 若失败,说明 fixture 协议有 bug。
    """

    def test_tolerance_config_keys(self, tolerance_config) -> None:
        """tolerance_config 必须包含 7 个键。"""
        expected_keys = {
            "FP32_ATOL", "FP32_RTOL",
            "BF16_ATOL", "BF16_RTOL",
            "GRAPH_BREAK_MAX", "GRAPH_COUNT_EXPECTED", "SYNC_HIT_MAX",
        }
        assert expected_keys.issubset(tolerance_config.keys())

    def test_tolerance_fp32_strict(self, tolerance_config) -> None:
        """FP32 阈值必须 ≤ 1e-5(协议规定)。"""
        assert tolerance_config["FP32_ATOL"] <= 1e-5
        assert tolerance_config["FP32_RTOL"] <= 1e-5

    def test_tolerance_bf16_relaxed(self, tolerance_config) -> None:
        """BF16 阈值必须 ≤ 1e-3(BF16 mantissa 7-bit 限制)。"""
        assert tolerance_config["BF16_ATOL"] <= 1e-3
        assert tolerance_config["BF16_RTOL"] <= 1e-3

    def test_bf16_wrap_inputs_preserves_non_tensors(self, torch_available) -> None:
        """bf16_wrap_inputs 不破坏非 Tensor 参数(需 torch)。"""
        args_bf, kwargs_bf = bf16_wrap_inputs(
            args=("string_arg", 42, None),
            kwargs={"flag": True},
        )
        assert args_bf == ("string_arg", 42, None)
        assert kwargs_bf == {"flag": True}