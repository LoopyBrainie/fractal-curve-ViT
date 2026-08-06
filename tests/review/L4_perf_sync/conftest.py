"""L4 算力与显存同步测试的领域 fixtures.

消费 tests/review/conftest.py 的共享 fixture,在此之上封装:
- sync_detector()
    → context manager,进入后 .item() / .tolist() / cudaSync 全部计数
- sdpa_backend_active()
    → context manager,进入后 scaled_dot_product_attention 被包装计数

实现要点
--------
- 用 `unittest.mock.patch.object` 包装 torch.Tensor.item / tolist,
  保证 patch 在 context exit 时自动恢复(线程安全 / 异常安全)。
- sync_detector 计数 ALL 命中;测试侧用 forward_path_calls 区分
  debug-only 调用(如 extra_repr)与 forward 路径调用。
- sdpa_backend_active 只在 Attention 类模块测试中使用。
"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, List, Tuple
from unittest.mock import patch

import pytest


# =============================================================================
# SyncReport 数据结构
# =============================================================================


@dataclass
class SyncReport:
    """sync_detector 上下文累积的隐式同步计数。"""

    item_count: int = 0
    tolist_count: int = 0
    synchronize_count: int = 0  # torch.cuda.synchronize 命中
    forward_path_calls: List[Tuple[str, str]] = field(default_factory=list)
    """[(api_name, caller_func_name), ...] — 供测试侧区分 debug 与 forward。"""

    @property
    def total_sync_hits(self) -> int:
        return self.item_count + self.tolist_count + self.synchronize_count


# =============================================================================
# Helper: 调用方函数名记录
# =============================================================================


def _record_caller(report: SyncReport, api_name: str) -> None:
    """记录调用方函数名(供测试侧区分 debug vs forward)。

    Stack 帧:
    - frame 0: _record_caller (当前)
    - frame 1: item_wrapper / tolist_wrapper(被 patch 后的方法)
    - frame 2: 真正的 caller(如 extra_repr / forward / _forward_like)
    """
    frame = inspect.currentframe()
    if frame is None or frame.f_back is None or frame.f_back.f_back is None:
        return
    caller_func = frame.f_back.f_back.f_code.co_name
    report.forward_path_calls.append((api_name, caller_func))


# =============================================================================
# Fixture: sync_detector(context manager 工厂)
# =============================================================================


@pytest.fixture
def sync_detector(torch_available: bool) -> Callable[[], Iterator[SyncReport]]:
    """工厂 fixture: `with sync_detector() as report: ...`。

    在上下文期间,任何 torch.Tensor.item / tolist / torch.cuda.synchronize
    调用都会被计数。Context 退出时 patch 自动恢复。

    Returns:
        contextmanager, yield 一个 SyncReport 实例。
    """
    import torch

    @contextmanager
    def _detector() -> Iterator[SyncReport]:
        report = SyncReport()

        orig_item = torch.Tensor.item

        def item_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            report.item_count += 1
            _record_caller(report, "item")
            return orig_item(self, *args, **kwargs)

        orig_tolist = torch.Tensor.tolist

        def tolist_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            report.tolist_count += 1
            _record_caller(report, "tolist")
            return orig_tolist(self, *args, **kwargs)

        patches = [
            patch.object(torch.Tensor, "item", item_wrapper),
            patch.object(torch.Tensor, "tolist", tolist_wrapper),
        ]
        if hasattr(torch, "cuda") and hasattr(torch.cuda, "synchronize"):
            orig_sync = torch.cuda.synchronize

            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                report.synchronize_count += 1
                _record_caller(report, "cuda.synchronize")
                return orig_sync(*args, **kwargs)

            patches.append(patch.object(torch.cuda, "synchronize", sync_wrapper))

        with _ExitStackLike(patches):
            yield report

    return _detector


class _ExitStackLike:
    """简易 ExitStack:批量激活 patch,异常安全。"""

    def __init__(self, patches: list) -> None:
        self._patches = patches

    def __enter__(self) -> "_ExitStackLike":
        for p in self._patches:
            p.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for p in reversed(self._patches):
            p.__exit__(exc_type, exc_val, exc_tb)


# =============================================================================
# Fixture: sdpa_backend_active(context manager 工厂)
# =============================================================================


@pytest.fixture
def sdpa_backend_active(torch_available: bool) -> Callable[[], Iterator[List[bool]]]:
    """工厂 fixture: `with sdpa_backend_active() as flag_list: ...`。

    flag_list[0] = True 表示 forward 期间至少调用一次
    `torch.nn.functional.scaled_dot_product_attention`。
    """
    import torch.nn.functional as F

    @contextmanager
    def _active() -> Iterator[List[bool]]:
        flag = [False]
        orig_sdpa = F.scaled_dot_product_attention

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            flag[0] = True
            return orig_sdpa(*args, **kwargs)

        with patch.object(F, "scaled_dot_product_attention", wrapper):
            yield flag

    return _active