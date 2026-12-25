"""tests/math_invariance/conftest.py — V3 重构验收共享 fixtures.

注意
----
- 必须延后导入 torch(避免 collection 阶段崩溃;torch 未装时优雅 skip)
- 默认 torch.manual_seed(42) — 跨 V2/V3 输入完全同源
- 提供 `_MockLevelsInfo` 避免 V2 patch 依赖 LevelsInfo 完整实现
- 加载 src/ 路径(允许 import V3 src 模块)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

# 让 v3 src/ 可被 import
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_V3_SRC = _PROJECT_ROOT / "src"
if str(_V3_SRC) not in sys.path:
    sys.path.insert(0, str(_V3_SRC))


# =============================================================================
# Mock — 最小化 LevelsInfo(避免 import V2 core.levels_info 全量依赖)
# =============================================================================


class _MockLevelsInfo:
    """最小化 LevelsInfo 模拟 — 只暴露 .paths 和 .depths 属性。

    V3 与 V2 RoPE 的 forward 签名都仅访问 .paths / .depths,不需要完整
    LevelsInfo(dataclass / 构造逻辑)。
    """

    def __init__(self, paths: Any, depths: Any) -> None:
        self.paths = paths
        self.depths = depths


# =============================================================================
# Fixtures: 通用
# =============================================================================


@pytest.fixture
def torch_available() -> bool:
    """若 torch 未装则 pytest.skip()。"""
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip(
            "torch not installed; install with `uv add torch==2.12.1` "
            "to enable math invariance tests."
        )
    return True


@pytest.fixture
def fixed_seed(torch_available: bool) -> None:
    """固定 torch 全局随机种子(同源 V2/V3 输入)。"""
    import torch

    torch.manual_seed(42)


@pytest.fixture
def fp32_inputs(torch_available: bool, fixed_seed: None) -> dict:
    """标准 FP32 输入 fixture(同源 V2/V3)。"""
    import torch

    B, H, N, L = 2, 4, 64, 8
    D = L * 8  # dim_per_subspace = 8 (满足偶数约束)
    return {
        "B": B, "H": H, "N": N, "L": L, "D": D,
        "x": torch.randn(B, H, N, D),
        "paths": torch.randint(0, 4, (B, N, L), dtype=torch.long),
        "depths": torch.randint(1, L + 1, (B, N), dtype=torch.long),
    }


@pytest.fixture
def bf16_inputs(torch_available: bool, fixed_seed: None) -> dict:
    """BF16 输入 fixture(同源 V2/V3,显式 bfloat16)。"""
    import torch

    B, H, N, L = 2, 4, 64, 8
    D = L * 8
    return {
        "B": B, "H": H, "N": N, "L": L, "D": D,
        "x": torch.randn(B, H, N, D).to(torch.bfloat16),
        "paths": torch.randint(0, 4, (B, N, L), dtype=torch.long),
        "depths": torch.randint(1, L + 1, (B, N), dtype=torch.long),
    }


@pytest.fixture
def forced_seed():
    """test 函数显式重设种子的 helper(避免 fixture 重置引入干扰)。"""

    def _set(seed: int) -> None:
        import torch

        torch.manual_seed(seed)

    return _set


# =============================================================================
# Fixtures: 同源 V2/V3 RoPE 实例
# =============================================================================


@pytest.fixture
def levels_info_factory(torch_available: bool):
    """构造 _MockLevelsInfo 实例的工厂。"""

    def _make(paths: Any, depths: Any) -> _MockLevelsInfo:
        return _MockLevelsInfo(paths=paths, depths=depths)

    return _make


@pytest.fixture
def make_rope_pair(torch_available: bool, fixed_seed: None):
    """工厂 fixture: `make_rope_pair(dim, max_level=8)` → (v2_rope, v3_rope)。

    V2 与 V3 必须用同一 dim 实例化,保证 HilbertTopologyLUT / 频率参数同步,
    数学等价性测试才能得出有效结论。
    """
    from tests.math_invariance._v2_baseline.fractal_rope_v2 import (
        DirectionAwareSubspacedRoPE_V2,
    )
    from fractal_curve_vit.models.fractal_rope import DirectionAwareSubspacedRoPE

    def _make(dim: int, max_level: int = 8):
        torch = pytest.importorskip("torch")
        torch.manual_seed(42)  # 双实例化前再次固定种子,确保参数 init 一致
        v2 = DirectionAwareSubspacedRoPE_V2(dim=dim, max_level=max_level)
        torch.manual_seed(42)
        v3 = DirectionAwareSubspacedRoPE(dim=dim, level_capacity=max_level)
        return v2, v3

    return _make