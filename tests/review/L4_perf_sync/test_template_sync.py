"""L4 算力与显存同步 — 模板测试(test_template_sync).

本文件是**样板**,演示如何为新迁移的 V2 模块编写 L4 同步检测测试。

模板用法:
1. 复制本文件 → test_<your_module>_sync.py
2. 替换 `_make_module()` 为该模块的实例化函数
3. 替换 `_make_input()` 为该模块的样本输入
4. 调整断言的 sync_report 字段名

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
    """实例化 ShapeStabilizer 作为 L4 测试目标。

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
# 模板:核心 L4 断言
# =============================================================================


class TestL4SyncDisciplineShapeStabilizer:
    """L4 — ShapeStabilizer Tensor 路径零隐式同步(已迁移模块示例)。

    验证核心契约:
    - get_nearest_bucket 路径零 .item() / .tolist() 命中  # V2 无 _tensor 后缀
    - pad_to_bucket 路径零 sync 命中(L3 重构后 fixed max_bucket 输出)

    V2 API:
    - ShapeStabilizer.get_nearest_bucket(k: Tensor) → Tensor
    - ShapeStabilizer.pad_to_bucket(tokens, levels, lengths, max_len=Tensor)
      → 4-tuple (tokens_p, levels_p, lengths, attn_mask)
    """

    def test_tensor_bucket_selection_zero_sync(
        self,
        sync_detector,
        tolerance_config,
    ) -> None:
        """Tensor 桶选择路径:零 .item()/.tolist()/.cudaSync 命中。"""
        stabilizer = _make_stabilizer()
        k = _make_k_input()

        with sync_detector() as report:
            # V2 API: get_nearest_bucket (Tensor-only,无 _tensor 后缀)
            _ = stabilizer.get_nearest_bucket(k)

        assert report.total_sync_hits <= tolerance_config["SYNC_HIT_MAX"], (
            f"sync_detector 命中 {report.total_sync_hits} 次 "
            f"(item={report.item_count}, tolist={report.tolist_count}, "
            f"sync={report.synchronize_count}); "
            f"路径详情: {report.forward_path_calls}"
        )

    def test_pad_to_bucket_zero_sync_when_max_len_provided(
        self,
        sync_detector,
        tolerance_config,
    ) -> None:
        """pad_to_bucket(max_len=已知 Tensor):0 同步点(L3 重构后契约)。"""
        import torch

        stabilizer = _make_stabilizer()
        B, K, D = 2, 100, 64
        tokens = torch.randn(B, K, D)
        levels = torch.ones(B, K, dtype=torch.long)
        lengths = torch.tensor([100, 100])

        with sync_detector() as report:
            # V2 API: pad_to_bucket 返回 4-tuple (L3 重构后 fixed max_bucket 输出)
            _t, _l, _ln, _mask = stabilizer.pad_to_bucket(
                tokens, levels, lengths, max_len=torch.tensor(128)
            )

        assert report.total_sync_hits <= tolerance_config["SYNC_HIT_MAX"], (
            f"pad_to_bucket 路径含 {report.total_sync_hits} 次同步; "
            f"路径详情: {report.forward_path_calls}"
        )

    def test_extra_repr_tolist_is_debug_only(
        self,
        sync_detector,
    ) -> None:
        """`extra_repr()` 允许 .tolist() 调用(debug-only);fixture 全部计数。

        测试代码用 `forward_path_calls` 区分:命中出现在 `extra_repr`
        中即视为合规;出现在 forward / __call__ 中即视为违规。
        """
        stabilizer = _make_stabilizer()

        with sync_detector() as report:
            _ = repr(stabilizer)  # 触发 extra_repr

        for api, caller in report.forward_path_calls:
            assert caller == "extra_repr", (
                f"tolist/item 出现在非 debug 路径: {api}@{caller}"
            )


# =============================================================================
# 模板:SDPA backend 激活验证(仅 Attention 模块需要)
# =============================================================================


class TestL4SDPABackendActivation:
    """L4 — SDPA backend 激活验证(以 SDPA 包装为示例)。

    注意:本测试不是 ShapeStabilizer 的契约,而是"如何验证 Attention
    模块调用了 SDPA"的样板。复制到 test_<attention_module>_sync.py
    后,替换 forward_call 为 Attention.forward(input)。
    """

    def test_attention_module_uses_sdpa(
        self,
        sdpa_backend_active,
    ) -> None:
        """示例:包装 SDPA 后,模拟 Attention forward,验证 flag=True。"""
        import torch

        with sdpa_backend_active() as flag:
            q = torch.randn(1, 4, 8, 16)
            k = torch.randn(1, 4, 8, 16)
            v = torch.randn(1, 4, 8, 16)
            _ = torch.nn.functional.scaled_dot_product_attention(q, k, v)
            assert flag[0] is True, "SDPA 应在 forward 期间被调用"

    def test_module_without_sdpa_flag_remains_false(
        self,
        sdpa_backend_active,
    ) -> None:
        """对照组:不调用 SDPA 时 flag 保持 False。"""
        import torch

        with sdpa_backend_active() as flag:
            x = torch.randn(4, 4)
            _ = x * 2
            assert flag[0] is False, "未调用 SDPA,flag 应保持 False"


# =============================================================================
# Skip 行为自检
# =============================================================================


class TestL4FixtureSanity:
    """L4 fixture 自身链路自检。"""

    def test_sync_detector_counts_item_calls(self, sync_detector) -> None:
        """sync_detector 必须能捕获 .item() 调用。"""
        import torch

        # .item() 需 scalar tensor,用 [0] 提取
        x = torch.tensor([1.0, 2.0, 3.0])

        with sync_detector() as report:
            _ = x[0].item()  # 故意触发 .item()
            _ = x.tolist()  # 故意触发 .tolist()

        assert report.item_count >= 1
        assert report.tolist_count >= 1

    def test_sync_detector_records_caller(self, sync_detector) -> None:
        """forward_path_calls 记录调用方函数名。"""
        import torch

        x = torch.tensor([1.0])

        def _forward_like():
            return x.item()

        with sync_detector() as report:
            _ = _forward_like()

        assert len(report.forward_path_calls) >= 1
        api_name, caller_name = report.forward_path_calls[0]
        assert api_name == "item"
        assert caller_name == "_forward_like"

    def test_sdpa_backend_active_returns_list_flag(self, sdpa_backend_active) -> None:
        """sdpa_backend_active 返回 list-wrapped flag(避免 closure 引用问题)。"""
        with sdpa_backend_active() as flag:
            assert isinstance(flag, list)
            assert len(flag) == 1
            assert flag[0] is False