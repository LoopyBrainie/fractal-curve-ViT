"""test_goal_2_0_foundation

Goal 2.0 Foundation Layer — 不变性自检测试

验证范围
========
1. constants.py: TEMPERATURE_MIN 值与 docstring 一致; LUT 表正确性
2. shape_stabilizer.py: 桶选择 / Padding / Tensor 路径数值稳定
3. lazy_diagnostics.py: 惰性触发 / 零开销构造

误差容忍: 1e-5 量级（FP32 浮点）
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

# 添加 src 到路径（与现有测试惯例一致）
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from fractal_curve_vit.core.constants import (  # noqa: E402
    EPS,
    GEOM_MAP_TABLE,
    GRAD_CLAMP_BOUND,
    HMFT_K_HARD_GLOBAL_POOL,
    LOGIT_CLAMP_BOUND,
    NEXT_DIR_TABLE,
    SCALE_CLAMP_BOUND,
    TEMPERATURE_MIN,
    HilbertTopologyLUT,
    clamp_temperature,
    compute_k_bounds,
    quadtree_node_count,
)
from fractal_curve_vit.utils.lazy_diagnostics import LazyDiagnostics  # noqa: E402
from fractal_curve_vit.utils.shape_stabilizer import ShapeStabilizer  # noqa: E402


# =============================================================================
# constants.py 测试
# =============================================================================


class TestConstants:
    """constants.py 不变性核对。"""

    def test_temperature_min_value(self) -> None:
        """TEMPERATURE_MIN 必须为 0.3（修正历史 docstring 错误 0.4 → 0.3）。"""
        assert TEMPERATURE_MIN == 0.3, (
            f"TEMPERATURE_MIN must be 0.3, got {TEMPERATURE_MIN}"
        )

    def test_numerical_bounds(self) -> None:
        """数值边界常量满足 FP16 安全约束。"""
        assert EPS == 1e-6
        assert LOGIT_CLAMP_BOUND == 10.0
        assert GRAD_CLAMP_BOUND == 20.0
        assert SCALE_CLAMP_BOUND == 15.0

    def test_hmft_k_hard_global_pool(self) -> None:
        """A5 公理：HMFT 硬 K 必须是 8。"""
        assert HMFT_K_HARD_GLOBAL_POOL == 8

    def test_quadtree_node_count(self) -> None:
        """几何级数公式正确性。"""
        assert quadtree_node_count(0) == 1
        assert quadtree_node_count(4) == 341  # 1 + 4 + 16 + 64 + 256
        # (4^(max_depth+1) - 1) // 3 = (4^9 - 1) // 3 = 87381
        # 旧测试断言 43691 是错误的（pre-existing bug，已修正）
        assert quadtree_node_count(8) == 87381

    def test_clamp_temperature_gradient_safe(self) -> None:
        """clamp_temperature 钳制结果必须 >= TEMPERATURE_MIN。"""
        assert clamp_temperature(0.1) == 0.3
        assert clamp_temperature(0.3) == 0.3
        assert clamp_temperature(1.0) == 1.0
        # 关键：不会返回 0.4（历史 docstring 错误值）
        assert clamp_temperature(0.2) != 0.4

    def test_compute_k_bounds(self) -> None:
        """K 边界计算符合 A5 + 覆盖率约束。"""
        K_min, K_max = compute_k_bounds(
            max_level=8,
            token_coverage_min=0.01,
            token_coverage_max=0.50,
            image_size=224,
        )
        assert K_min >= 8  # K_MIN_HARD_LIMIT
        assert K_max <= 8192  # K_MAX_HARD_LIMIT
        assert K_min <= K_max

    def test_next_dir_table_values(self) -> None:
        """NEXT_DIR_TABLE 拓扑递推语义正确。

        数学契约
        ----------
        Parent Up (0): q0→Right, q1→Up, q2→Left, q3→Down
        """
        assert NEXT_DIR_TABLE.shape == (4, 4)
        assert NEXT_DIR_TABLE.dtype == torch.long
        # Parent Up 的第 1 列（q1）应保持 Up（0）
        assert NEXT_DIR_TABLE[0, 1].item() == 0
        # Parent Up 的第 0 列（q0）应转 Right（1）
        assert NEXT_DIR_TABLE[0, 0].item() == 1

    def test_geom_map_table_values(self) -> None:
        """GEOM_MAP_TABLE 几何重映射语义正确。"""
        assert GEOM_MAP_TABLE.shape == (4, 4)
        assert GEOM_MAP_TABLE.dtype == torch.long
        # Up 方向: 标准 Z-序（identity）
        assert GEOM_MAP_TABLE[0].tolist() == [0, 1, 2, 3]

    def test_hilbert_topology_lut_as_buffer(self) -> None:
        """HilbertTopologyLUT 必须将 LUT 注册为 nn.Module buffer。"""
        lut = HilbertTopologyLUT()
        assert isinstance(lut, torch.nn.Module)
        # Buffer 存在性
        assert "next_dir_table" in dict(lut.named_buffers())
        assert "geom_map_table" in dict(lut.named_buffers())
        # persistent=False — 不参与 state_dict
        sd = lut.state_dict()
        assert "next_dir_table" not in sd
        assert "geom_map_table" not in sd

    def test_hilbert_topology_lut_uses_cloned_tensor(self) -> None:
        """buffer 必须 clone，禁止 alias module-level 常量。"""
        lut = HilbertTopologyLUT()
        # 写入 buffer 不影响 module-level 常量
        with torch.no_grad():
            lut.next_dir_table.zero_()
        assert NEXT_DIR_TABLE[0, 0].item() == 1  # 原值保持

    def test_hilbert_topology_lut_device_migration(self) -> None:
        """buffer 跟随 .to(device) 迁移（CPU 模拟）。"""
        lut = HilbertTopologyLUT()
        lut_cpu = lut.to("cpu")
        assert lut_cpu.next_dir_table.device.type == "cpu"


# =============================================================================
# shape_stabilizer.py 测试
# =============================================================================


class TestShapeStabilizer:
    """shape_stabilizer.py 不变性核对。"""

    def test_default_buckets(self) -> None:
        """默认桶配置符合 INVARIANTS_AND_AUDIT §2.4。"""
        s = ShapeStabilizer()
        expected = [128, 256, 512, 1024, 2048, 4096, 8192]
        assert s.buckets.tolist() == expected
        assert s._num_buckets == 7
        assert s._max_bucket == 8192

    def test_non_ascending_buckets_rejected(self) -> None:
        """非升序桶序列必须抛 ValueError。"""
        with pytest.raises(ValueError, match="must be ascending"):
            ShapeStabilizer(low_frequency_buckets=(128, 64))

    def test_get_nearest_bucket_scalar_tensor(self) -> None:
        """scalar Tensor 桶选择：min{b >= k}（torch.searchsorted 路径）。"""
        s = ShapeStabilizer()
        # k = 1 → bucket = 128
        result = s.get_nearest_bucket(torch.tensor(1))
        assert result.item() == 128
        # k = 128 → bucket = 128（leftmost insertion point = 0）
        result = s.get_nearest_bucket(torch.tensor(128))
        assert result.item() == 128
        # k = 100 → bucket = 128
        result = s.get_nearest_bucket(torch.tensor(100))
        assert result.item() == 128
        # k = 8192 → bucket = 8192
        result = s.get_nearest_bucket(torch.tensor(8192))
        assert result.item() == 8192
        # 边界：超出 max_bucket 时回退
        result = s.get_nearest_bucket(torch.tensor(9000))
        assert result.item() == 8192

    def test_get_nearest_bucket_batch_tensor(self) -> None:
        """batch Tensor 桶选择：shape 广播对齐。"""
        s = ShapeStabilizer()
        k = torch.tensor([1, 129, 257, 9000])
        result = s.get_nearest_bucket(k)
        expected = torch.tensor([128, 256, 512, 8192])
        assert torch.allclose(result, expected), (
            f"Bucket mismatch: got {result.tolist()}, expected {expected.tolist()}"
        )

    def test_get_nearest_bucket_2d_tensor(self) -> None:
        """2D Tensor 桶选择：保持 input shape。"""
        s = ShapeStabilizer()
        k = torch.tensor([[1, 129], [257, 9000]])  # [2, 2]
        result = s.get_nearest_bucket(k)
        assert result.shape == (2, 2)
        assert torch.allclose(
            result, torch.tensor([[128, 256], [512, 8192]])
        )

    def test_pad_to_bucket_fast_path(self) -> None:
        """K == max_bucket 时零分配，mask 仍生成（L3 重构后 fixed-shape）。"""
        s = ShapeStabilizer()
        tokens = torch.randn(2, 128, 64)
        levels = torch.zeros(2, 128, dtype=torch.long)
        lengths = torch.tensor([128, 128])
        t_out, l_out, len_out, mask = s.pad_to_bucket(
            tokens, levels, lengths, max_len=torch.tensor(128)
        )
        # L3 重构后:K < max_bucket 时仍 padding 到 max_bucket=8192
        # lengths=128, max_bucket=8192, 后 1920 个是 padding 0
        assert t_out.shape == (2, 8192, 64)
        assert l_out.shape == (2, 8192)
        assert torch.equal(len_out, lengths)
        # mask 始终生成:[B, max_bucket] bool
        assert mask.shape == (2, 8192)
        assert mask.dtype == torch.bool
        # lengths=128,前 128 True,后 1920 False
        assert mask[:, :128].all()
        assert not mask[:, 128:].any()

    def test_pad_to_bucket_slow_path(self) -> None:
        """slow path：K=100 → pad 到 max_bucket=8192，padding 8092 个 0，mask 正确生成。"""
        s = ShapeStabilizer()
        B, K, D = 2, 100, 64
        tokens = torch.randn(B, K, D)
        levels = torch.ones(B, K, dtype=torch.long)
        lengths = torch.tensor([100, 100])
        t_out, l_out, len_out, mask = s.pad_to_bucket(tokens, levels, lengths)
        # L3 重构后:输出形状固定为 max_bucket=8192
        assert t_out.shape == (B, 8192, D)
        assert l_out.shape == (B, 8192)
        # 前 100 个保留原值
        assert torch.equal(t_out[:, :100, :], tokens)
        assert torch.equal(l_out[:, :100], levels)
        # 后 1948 个 padding (0 / -1)
        assert torch.equal(t_out[:, 100:, :], torch.zeros(2, 8092, 64))
        assert torch.equal(l_out[:, 100:], torch.full((2, 8092), -1, dtype=torch.long))
        # mask: positions < lengths, shape (B, max_bucket)
        assert mask.shape == (B, 8192)
        assert mask.dtype == torch.bool
        assert mask[:, :100].all()
        assert not mask[:, 100:].any()

    def test_pad_to_bucket_truncation_up(self) -> None:
        """K > max_bucket 时回退到 max_bucket，触发截断路径（L3 重构后 fixed-shape）。"""
        s = ShapeStabilizer()
        B, K, D = 1, 9000, 16
        tokens = torch.randn(B, K, D)
        levels = torch.ones(B, K, dtype=torch.long)
        lengths = torch.tensor([9000])
        # K=9000 > max_bucket=8192 → 截断到 max_bucket
        t_out, l_out, _, mask = s.pad_to_bucket(
            tokens, levels, lengths, max_len=torch.tensor(9000)
        )
        assert t_out.shape == (B, 8192, D)
        assert l_out.shape == (B, 8192)
        # 截断路径：保留前 8192 个原值，无 padding 区域
        assert torch.equal(t_out[0, :8192, :], tokens[0, :8192, :])
        assert torch.equal(l_out[0, :8192], levels[0, :8192])
        # mask: positions < lengths=9000,但 mask 长度固定为 max_bucket=8192
        # 所有 mask 位置都小于 9000,所以全部 True
        assert mask.shape == (1, 8192)
        assert mask.all()

    def test_pad_to_bucket_defensive_max_len(self) -> None:
        """max_len 不影响输出形状(L3 重构后 fixed-shape),仅用于 mask 推导辅助。

        场景:caller 误传 max_len=512,K=700。
        新行为:输出形状固定为 max_bucket=8192(与 max_len 无关)。
        """
        s = ShapeStabilizer()
        B, K, D = 2, 700, 64
        tokens = torch.randn(B, K, D)
        levels = torch.ones(B, K, dtype=torch.long)
        lengths = torch.tensor([700, 650])
        t_out, l_out, _, mask = s.pad_to_bucket(
            tokens, levels, lengths, max_len=torch.tensor(512)
        )
        # L3 重构后:输出形状固定为 max_bucket=8192
        assert t_out.shape == (B, 8192, D)
        assert l_out.shape == (B, 8192)
        # 前 700 个保留原值
        assert torch.equal(t_out[:, :700, :], tokens)
        assert torch.equal(l_out[:, :700], levels)
        # 后 7492 个 padding (8192 - 700)
        assert torch.equal(t_out[:, 700:, :], torch.zeros(2, 7492, 64))
        assert torch.equal(l_out[:, 700:], torch.full((2, 7492), -1, dtype=torch.long))
        # mask: positions < lengths, shape (B, 8192)
        assert mask.shape == (B, 8192)
        assert mask[0, :700].all()
        assert not mask[0, 700:].any()
        assert mask[1, :650].all()
        assert not mask[1, 650:].any()

    def test_pad_to_bucket_mask_correctness(self) -> None:
        """mask 的 True/False 边界:positions < lengths[:, None]。"""
        s = ShapeStabilizer()
        B, K, D = 1, 100, 8
        tokens = torch.zeros(B, K, D)
        levels = torch.zeros(B, K, dtype=torch.long)
        # lengths < max_bucket,触发 padding 路径
        lengths = torch.tensor([50])
        _, _, _, mask = s.pad_to_bucket(tokens, levels, lengths)
        # L3 重构后:mask 长度固定为 max_bucket=8192, lengths=50, mask = positions < 50
        assert mask.shape == (1, 8192)
        assert mask[0, :50].all()
        assert not mask[0, 50:].any()

    def test_pad_to_bucket_fixed_shape_contract(self) -> None:
        """L3 重构契约:不论 K 大小,输出 shape 固定为 (B, max_bucket, ...)。"""
        s = ShapeStabilizer()
        B, D = 3, 16
        # 各种 K 值,所有输出都是 max_bucket=8192
        for K in [50, 128, 700, 8192, 9000]:
            t = torch.randn(B, K, D)
            lv = torch.ones(B, K, dtype=torch.long)
            ln = torch.tensor([K] * B)
            t_out, l_out, _, mask = s.pad_to_bucket(t, lv, ln)
            assert t_out.shape == (B, 8192, D), (
                f"K={K}: expected (B, 8192, D), got {tuple(t_out.shape)}"
            )
            assert l_out.shape == (B, 8192)
            assert mask.shape == (B, 8192)

    def test_pad_coordinates_origin_padding(self) -> None:
        """坐标 padding 必须是 (0, 0)，深度 padding 必须是 -1（L3 重构后 fixed-shape）。"""
        s = ShapeStabilizer()
        coords = torch.tensor([[[1, 2], [3, 4]]])  # [1, 2, 2]
        levels = torch.tensor([[1, 2]])
        coords_out, levels_out = s.pad_coordinates(
            coords, levels, k_bucket=torch.tensor(5)
        )
        # L3 重构后:输出形状固定为 max_bucket=8192
        assert coords_out.shape == (1, 8192, 2)
        assert levels_out.shape == (1, 8192)
        # 前 2 个保留
        assert torch.equal(coords_out[0, :2], torch.tensor([[1, 2], [3, 4]]))
        assert torch.equal(levels_out[0, :2], torch.tensor([1, 2]))
        # 后 8190 个 padding (0 / -1)
        assert torch.equal(coords_out[0, 2:], torch.zeros(8190, 2))
        assert torch.equal(levels_out[0, 2:], torch.full((8190,), -1))

    def test_pad_coordinates_truncation(self) -> None:
        """K > max_bucket 时的截断路径（L3 重构后 fixed-shape）。"""
        s = ShapeStabilizer()
        coords = torch.randn(1, 100, 2)
        levels = torch.ones(1, 100, dtype=torch.long)
        coords_out, levels_out = s.pad_coordinates(
            coords, levels, k_bucket=torch.tensor(50)
        )
        # L3 重构后:输出形状固定为 max_bucket=8192
        assert coords_out.shape == (1, 8192, 2)
        assert levels_out.shape == (1, 8192)
        # K=100 < max_bucket=8192 → padding,不是真截断
        # 真截断由 K > 8192 触发(见 test_pad_to_bucket_truncation_up)
        assert torch.equal(coords_out[0, :100], coords[0])
        assert torch.equal(levels_out[0, :100], levels[0])

    def test_pad_coordinates_reuse_bucket_tensor(self) -> None:
        """复用 pad_to_bucket 的 bucket Tensor（与 caller 模式一致）。"""
        s = ShapeStabilizer()
        coords = torch.randn(2, 100, 2)
        levels = torch.ones(2, 100, dtype=torch.long)
        tokens = torch.zeros(2, 100, 4)
        lengths = torch.tensor([100, 100])
        # pad_to_bucket 调用一次,返回 4-tuple
        _, _, _, _ = s.pad_to_bucket(tokens, levels, lengths)
        # caller 模式:单独获取 bucket tensor 传给 pad_coordinates
        # k_bucket 参数为向后兼容保留,不再决定 shape
        bucket = s.get_nearest_bucket(lengths.max())  # tensor(128)
        coords_out, levels_out = s.pad_coordinates(coords, levels, k_bucket=bucket)
        # L3 重构后:输出形状固定为 max_bucket=8192
        assert coords_out.shape == (2, 8192, 2)
        assert levels_out.shape == (2, 8192)

    def test_numerical_invariant_1e_5(self) -> None:
        """K=300 → bucket=512; 误差 < 1e-5（FP32 容忍）。"""
        s = ShapeStabilizer()
        k_bucket = s.get_nearest_bucket(torch.tensor(300))
        expected_bucket = 512  # 300 > 256, nearest = 512
        assert abs(k_bucket.item() - expected_bucket) < 1e-5


# =============================================================================
# lazy_diagnostics.py 测试
# =============================================================================


class _MockModel:
    """LazyDiagnostics 使用的 mock 模型。"""

    def __init__(self, diag_data: dict | None = None) -> None:
        self._fill_count = 0
        self._diag_data = diag_data or {"entropy": 0.5, "depth_used": 3}

    def _fill_lazy_diagnostics(self, target: LazyDiagnostics) -> None:
        self._fill_count += 1
        target._filled = self._diag_data


class TestLazyDiagnostics:
    """lazy_diagnostics.py 不变性核对。"""

    def test_construction_zero_overhead(self) -> None:
        """__init__ 零 Tensor 运算 — 仅 2 行 Python 赋值。"""
        model = _MockModel()
        diag = LazyDiagnostics(model)
        assert diag._model is model
        assert diag._filled is False

    def test_lazy_fill_on_first_access(self) -> None:
        """首次访问触发填充; 后续访问直接读取。"""
        model = _MockModel()
        diag = LazyDiagnostics(model)
        assert model._fill_count == 0
        val = diag["entropy"]
        assert val == 0.5
        assert model._fill_count == 1
        val = diag["entropy"]
        assert val == 0.5
        assert model._fill_count == 1

    def test_dunder_methods_trigger_fill(self) -> None:
        """所有 dunder 方法都委托给 _ensure_filled。"""
        model = _MockModel()
        diag = LazyDiagnostics(model)
        _ = diag["depth_used"]
        assert model._fill_count == 1
        diag._filled = False
        _ = "entropy" in diag
        assert model._fill_count == 2
        diag._filled = False
        _ = bool(diag)
        assert model._fill_count == 3
        diag._filled = False
        _ = repr(diag)
        assert model._fill_count == 4

    def test_get_with_default(self) -> None:
        """get() 在缺失键时返回 default。"""
        model = _MockModel({"entropy": 0.5})
        diag = LazyDiagnostics(model)
        assert diag.get("entropy") == 0.5
        assert diag.get("missing", -1.0) == -1.0

    def test_keys_values_items(self) -> None:
        """keys/values/items 透传 dict 视图。"""
        model = _MockModel({"a": 1, "b": 2})
        diag = LazyDiagnostics(model)
        assert list(diag.keys()) == ["a", "b"]
        assert list(diag.values()) == [1, 2]
        assert list(diag.items()) == [("a", 1), ("b", 2)]

    def test_iteration(self) -> None:
        """__iter__ 透传 dict 迭代。"""
        model = _MockModel({"a": 1, "b": 2})
        diag = LazyDiagnostics(model)
        keys = [k for k in diag]
        assert keys == ["a", "b"]

    def test_slots_prevent_arbitrary_attrs(self) -> None:
        """__slots__ 限制属性（防止 Tensor 误注入）。"""
        model = _MockModel()
        diag = LazyDiagnostics(model)
        with pytest.raises(AttributeError):
            diag.invalid_attr = "should fail"

    def test_no_tensor_in_construction(self) -> None:
        """构造期不创建任何 Tensor — 验证对 Dynamo 零干预。"""
        model = _MockModel()
        diag = LazyDiagnostics(model)
        assert isinstance(diag._filled, bool)
        assert not isinstance(diag._model, torch.Tensor)


# =============================================================================
# 集成测试 — 3 模块协作
# =============================================================================


class TestIntegration:
    """Goal 2.0 三模块集成验证。"""

    def test_constants_lut_in_stabilizer_module(self) -> None:
        """LUT 常量与 HilbertTopologyLUT 数值一致。"""
        lut = HilbertTopologyLUT()
        torch.testing.assert_close(
            lut.next_dir_table.float(), NEXT_DIR_TABLE.float()
        )
        torch.testing.assert_close(
            lut.geom_map_table.float(), GEOM_MAP_TABLE.float()
        )

    def test_diagnostics_with_stabilizer_passthrough(self) -> None:
        """LazyDiagnostics 包装 + ShapeStabilizer 无冲突。"""
        stabilizer = ShapeStabilizer()

        class _Model:
            def __init__(self) -> None:
                self._diag: LazyDiagnostics | None = None

            def _fill_lazy_diagnostics(self, target: LazyDiagnostics) -> None:
                target._filled = {
                    "max_bucket": stabilizer._max_bucket,
                    "num_buckets": stabilizer._num_buckets,
                }

        model = _Model()
        diag = LazyDiagnostics(model)
        assert diag["max_bucket"] == 8192
        assert diag["num_buckets"] == 7


class TestCodeReviewFixes:
    """Code Review 8 项反馈的针对性测试（覆盖 LOW 修复点）。"""

    def test_hilbert_topology_lut_buffer_content_matches(self) -> None:
        """LOW-3: HilbertTopologyLUT buffer 内容必须 == module-level 常量。

        修复前：`test_hilbert_topology_lut_uses_cloned_tensor` 只验证隔离性，
        未验证内容一致性。现新增 buffer 内容一致性测试。
        """
        lut = HilbertTopologyLUT()
        torch.testing.assert_close(
            lut.next_dir_table.float(), NEXT_DIR_TABLE.float()
        )
        torch.testing.assert_close(
            lut.geom_map_table.float(), GEOM_MAP_TABLE.float()
        )

    def test_compute_k_bounds_without_token_coverage_max(self) -> None:
        """LOW-4: compute_k_bounds 的 token_coverage_max=None 分支。"""
        # 当 token_coverage_max=None，使用 target_ratio=0.5 推导
        K_min, K_max = compute_k_bounds(
            max_level=8,
            token_coverage_min=0.01,
            token_coverage_max=None,
            image_size=224,
        )
        # N=43691, target_ratio=0.5 → K_max ≈ 21845 (clipped to 8192)
        assert K_min >= 8
        assert K_max == 8192  # K_MAX_HARD_LIMIT clip

    def test_construction_zero_sync(self) -> None:
        """MEDIUM-1 修复验证：__init__ 不再触发 .item() 同步。"""
        # 修复前：int(self.buckets[-1].item()) 需要 Tensor CPU 同步
        # 修复后：直接从 Python tuple 取值，零 Tensor 操作
        # 间接验证：构造后 _max_bucket 数值正确（与旧实现一致）
        s = ShapeStabilizer()
        assert s._max_bucket == 8192
        assert s._num_buckets == 7
        # 显式再算一次 Python tuple 最大值，验证语义一致
        assert s._max_bucket == s.high_freq_buckets[-1].item()
