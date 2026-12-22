"""lazy_diagnostics

FractalCurveViT Utilities Layer — Lazy Diagnostics Wrapper (Dynamo 零干预)

设计目标
========

将模型内部诊断字段（如 entropy、budget error、dead nodes）从 forward 热路径
剥离到访问时再计算，避免 torch.compile 触发 cudagraphs 失败。

原理
----

:cudagraphs 兼容性要求 forward 路径零 CPU 同步。诊断字段若在 forward 内
计算（如 .item() / .cpu()），会强制同步，导致图重编译或运行时错误。

本模块通过惰性求值解决：

- 构造时仅保存 model 引用 + 标志位（Python 赋值 2 行，零 Tensor）
- 任何诊断访问触发 _ensure_filled() → _model._fill_lazy_diagnostics(self)
- 实际计算发生在训练循环 / 评估器（不在 cudagraphs 范围内）

隔离机制
--------

诊断开关默认关闭时（典型场景）：

- __init__：2 行 Python 赋值，无 Tensor 运算
- 字段访问：仍会触发 _ensure_filled，但模型内置 _fill_lazy_diagnostics
  实现会判断开关；开关关闭时仅返回空 dict，零开销

这保证对 Dynamo / torch.compile 零干预。

重构核心契约
------------

- 零 LRU Cache 装饰（详 MODULE_REFACTOR_DECISIONS.md）
- 零 CPU 同步算子（构造期 0 次 .item()）
- 零 Tensor-backed state（仅 _model 引用 + _filled 标志）
- 零对外部模块的硬依赖（仅 Any 类型注解）
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union


class LazyDiagnostics:
    """延迟诊断包装器（Lazy Diagnostics Wrapper）。

    将模型诊断字段从 forward 热路径剥离到访问时再计算。

    Attributes:
        _model: 持有底层模型（通常带 _fill_lazy_diagnostics 方法）
        _filled: 懒标志 — 初始为 False，填充后变为诊断 dict

    Examples:
        >>> class Model:
        ...     def _fill_lazy_diagnostics(self, target):
        ...         target._filled = {"entropy": 0.5, "depth_used": 3}
        >>> model = Model()
        >>> diag = LazyDiagnostics(model)
        >>> diag["entropy"]  # 触发 _fill_lazy_diagnostics
        0.5
        >>> "depth_used" in diag
        True
        >>> bool(diag)
        True
        >>> repr(diag)
        "{'entropy': 0.5, 'depth_used': 3}"
    """

    __slots__ = ("_model", "_filled")

    # 类型注解：_filled 初始为 Python bool（False），填充后变为 dict
    # 使用 Union[bool, Dict] 是因为它需要同时承载两种状态
    _model: Any
    _filled: Union[bool, Dict[str, Any]]

    def __init__(self, model: Any) -> None:
        """构造 LazyDiagnostics 包装器。

        Args:
            model: 持有底层模型，需实现 _fill_lazy_diagnostics(target) 方法
                   接受 target（LazyDiagnostics 实例）并通过修改 target._filled
                   字段回填诊断数据

        Note:
            __init__ 仅做 2 行 Python 赋值，零 Tensor 运算 → 对 Dynamo 零干预。
        """
        self._model = model
        self._filled = False

    def _ensure_filled(self) -> None:
        """惰性触发：仅在字段首次访问时调用模型的填充方法。

        典型调用流程
        ------------
        1. 训练循环执行 loss = model(...) — 不触发（__init__ 之后未访问）
        2. logger / evaluator 读取 Lazydiagnostics["entropy"] — 触发
        3. 模型 _fill_lazy_diagnostics 计算诊断字段，写入 self._filled
        4. 后续访问直接读取 _filled，不重复计算
        """
        if self._filled is False:
            self._model._fill_lazy_diagnostics(self)

    # ==================================================================
    # Dunder 方法 — 全部委托给 _ensure_filled 然后透传
    # ==================================================================

    def __repr__(self) -> str:
        """诊断字典的 repr（触发填充）。"""
        self._ensure_filled()
        return repr(self._filled)

    def __getitem__(self, key: str) -> Any:
        """字典式访问：Lazydiagnostics["entropy"]."""
        self._ensure_filled()
        return self._filled[key]

    def get(self, key: str, default: Optional[Any] = None) -> Any:
        """字典式 get：Lazydiagnostics.get("entropy", 0.0)."""
        self._ensure_filled()
        return self._filled.get(key, default)

    def __bool__(self) -> bool:
        """布尔判断：可在 if 表达式中使用（如 if diag: log(...)）。"""
        self._ensure_filled()
        return bool(self._filled)

    def __contains__(self, key: str) -> bool:
        """in 操作符: "entropy" in diag."""
        self._ensure_filled()
        return key in self._filled

    def __iter__(self):  # type: ignore[no-untyped-def]
        """迭代器支持：for k in diag."""
        self._ensure_filled()
        return iter(self._filled)

    def keys(self):  # type: ignore[no-untyped-def]
        """诊断 keys 视图（触发填充）。"""
        self._ensure_filled()
        return self._filled.keys()

    def values(self):  # type: ignore[no-untyped-def]
        """诊断 values 视图（触发填充）。"""
        self._ensure_filled()
        return self._filled.values()

    def items(self):  # type: ignore[no-untyped-def]
        """诊断 items 视图（触发填充）。"""
        self._ensure_filled()
        return self._filled.items()


__all__ = ["LazyDiagnostics"]
