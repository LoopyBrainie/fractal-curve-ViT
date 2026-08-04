"""L2 数学等价性测试的领域 fixtures.

消费 tests/review/conftest.py 的共享 fixture,在此基础上提供
L2 特有的"前向对"工厂与 BF16 自动转换辅助。

关键 fixtures
------------
- v1_v2_module_pair(dotted_path)
    → (v1_module, v2_module) — 任一缺失则 pytest.skip()

辅助函数
--------
- bf16_wrap_inputs(args, kwargs)
    → (bf16_args, bf16_kwargs) — 适配 CPU-only 环境的 BF16 forward
- assert_outputs_close(out_v1, out_v2, dtype, tolerance_config)
    → 统一封装 FP32/BF16 误差断言,引用 tolerance_config
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

import pytest


# =============================================================================
# Helper: BF16 输入包装(跨平台:有 CUDA 用 autocast,无 CUDA 用 dtype 转换)
# =============================================================================


def bf16_wrap_inputs(
    args: tuple,
    kwargs: dict,
) -> Tuple[tuple, dict]:
    """把 forward 输入参数原地转 BF16(CPU 路径) — 保留 shape/dtype 兼容。

    GPU 路径下推荐使用 `torch.autocast(device_type='cuda', dtype=torch.bfloat16)`
    context manager(由测试代码自行控制,不在本 fixture 包裹)。
    """
    import torch

    def _to_bf16(x: Any) -> Any:
        if isinstance(x, torch.Tensor) and x.is_floating_point():
            return x.to(torch.bfloat16)
        return x

    new_args = tuple(_to_bf16(a) for a in args)
    new_kwargs = {k: _to_bf16(v) for k, v in kwargs.items()}
    return new_args, new_kwargs


# =============================================================================
# Helper: 统一断言(由测试调用,不作为 fixture)
# =============================================================================


def assert_outputs_close(
    out_v1: Any,
    out_v2: Any,
    dtype: str,
    tolerance_config: dict,
) -> None:
    """按 dtype 选用 tolerance_config 中的阈值,断言 out_v1 与 out_v2 数值等价。

    Args:
        out_v1: V1 oracle forward 输出
        out_v2: V2 module forward 输出
        dtype: "fp32" 或 "bf16"
        tolerance_config: tests/review/conftest.py 的 fixture
    """
    import torch

    if dtype == "fp32":
        atol = tolerance_config["FP32_ATOL"]
        rtol = tolerance_config["FP32_RTOL"]
    elif dtype == "bf16":
        atol = tolerance_config["BF16_ATOL"]
        rtol = tolerance_config["BF16_RTOL"]
    else:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected 'fp32' / 'bf16'")

    torch.testing.assert_close(out_v2, out_v1, atol=atol, rtol=rtol)


# =============================================================================
# Fixture: V1 / V2 模块对(工厂)
# =============================================================================


@pytest.fixture
def v1_v2_module_pair(
    v1_oracle_loader: Callable[[str], Optional[Any]],
    v2_module_loader: Callable[[str], Optional[Any]],
    torch_available: bool,
) -> Callable[[str], Tuple[Any, Any]]:
    """工厂 fixture: `pair("core.constants")` → (v1_mod, v2_mod)。

    任一缺失即 pytest.skip()(典型场景:V1 无新模块 / V2 尚未迁移)。

    Returns:
        Callable 接受 `dotted_path` (e.g. "core.constants"),返回模块对象对。
    """

    def _pair(dotted_path: str) -> Tuple[Any, Any]:
        v1 = v1_oracle_loader(dotted_path)
        v2 = v2_module_loader(dotted_path)
        missing = []
        if v1 is None:
            missing.append("V1")
        if v2 is None:
            missing.append("V2")
        if missing:
            pytest.skip(
                f"module '{dotted_path}' not importable: {', '.join(missing)}. "
                f"Complete V2 migration or verify V1 baseline mount."
            )
        return v1, v2

    return _pair


# =============================================================================
# Fixture: 共享输入工厂 (可选)
# =============================================================================


@pytest.fixture
def sample_image_tensor(torch_available: bool, fp32_seed: int):
    """典型 224×224×3 输入图像 tensor(L2 测试共享)。

    Returns:
        torch.Tensor  shape=[1, 3, 224, 224]  dtype=torch.float32
    """
    import torch

    generator = torch.Generator().manual_seed(fp32_seed)
    return torch.randn(1, 3, 224, 224, generator=generator, dtype=torch.float32)


@pytest.fixture
def sample_token_batch(torch_available: bool, fp32_seed: int):
    """典型 token batch 输入 [B, K, D] (L2 测试共享)。

    Returns:
        torch.Tensor  shape=[2, 64, 32]  dtype=torch.float32
    """
    import torch

    generator = torch.Generator().manual_seed(fp32_seed)
    return torch.randn(2, 64, 32, generator=generator, dtype=torch.float32)