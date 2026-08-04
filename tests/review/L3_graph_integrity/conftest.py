"""L3 图完整性测试的领域 fixtures.

消费 tests/review/conftest.py 的共享 fixture,在其上封装:
- dynamo_explain(fn, *args, **kwargs)
    → torch._dynamo.explain(fn)(*args, **kwargs) 的薄包装

注意
----
- torch._dynamo.explain() 在不同 torch 版本间 API 略有差异(2.0+ 稳定,
  2.5+ 增加 graph_break_reasons 字段)。本 fixture 不依赖任何特定
  字段,仅断言 graph_break_count / graph_count,跨版本兼容。
- dynamo.explain 会触发 Dynamo trace,首次调用有 ~1s 编译开销。
  测试套件应避免重复 explain 同一函数 — 用 functools.lru_cache
  是测试侧的优化,不在 fixture 内部实现。
"""

from __future__ import annotations

from typing import Any, Callable

import pytest


@pytest.fixture
def dynamo_explain(torch_available: bool) -> Callable[..., Any]:
    """工厂 fixture: `explain(fn, *args, **kwargs)` → dynamo Explain 对象。

    返回的 Explain 对象典型字段:
        .graph_break_count    int — 0 表示零图断裂
        .graph_count          int — 1 表示单一 Full Graph
        .graph_break_reasons  list[str] | None — 断裂原因明细
        .op_count             int — 算子数(诊断用)

    测试代码应断言:
        assert expl.graph_break_count == tolerance_config["GRAPH_BREAK_MAX"]
        assert expl.graph_count == tolerance_config["GRAPH_COUNT_EXPECTED"]
    """
    import torch._dynamo as dynamo

    def _explain(fn: Callable, *args: Any, **kwargs: Any) -> Any:
        return dynamo.explain(fn)(*args, **kwargs)

    return _explain