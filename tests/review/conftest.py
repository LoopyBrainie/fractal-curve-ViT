"""Shared fixtures for the 3D review test suite (L2 / L3 / L4).

This conftest provides fixtures that all three review dimensions share:

    v1_worktree_path / v1_sys_path    — mount V1 baseline as git worktree
    v2_sys_path                       — add V2 src to sys.path
    v1_oracle_loader(dotted_path)     — import V1  vit_pytorch.<dotted_path>
    v2_module_loader(dotted_path)     — import V2  fractal_curve_vit.<dotted_path>
    torch_available                   — pytest.skip() if torch not installed
    fp32_seed / bf16_seed             — deterministic seeds for forward pairs
    tolerance_config                  — 3D review thresholds (single source)

注意
----
- 本文件**禁止**顶层 `import torch` — 否则 torch 未安装时,pytest 收集
  会因 ImportError 直接崩溃,无法 skip。torch 相关 fixture 在函数体内
  延迟导入。
- V1 baseline 由 `git worktree add` 挂载到 OS 临时目录,惰性创建,仅在
  首次 fixture 调用时执行。
- L2 / L3 / L4 子目录 conftest 进一步封装领域 fixture。

详见 tests/review/README.md 三维协议总览。
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

# =============================================================================
# 路径与命名常量 (Path & Naming Constants)
# =============================================================================

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
"""项目根目录 = tests/review/conftest.py 的 parents[2]。"""

V1_BASELINE_TAG: str = "pre-reconstruction-baseline-v1"
"""V1 baseline git tag (含完整 V1 src/ tree)。"""

V1_WORKTREE_DEFAULT: Path = (
    Path(tempfile.gettempdir()) / "fractal-curve-vit-v1-baseline"
)
"""V1 baseline 临时 worktree 路径(跨平台:Windows→%TEMP%,POSIX→/tmp)。

环境变量 `FCV_V1_WORKTREE` 可覆盖(便于 CI / Docker 自定义路径)。
"""

V1_PACKAGE_NAME: str = "vit_pytorch"
"""V1 时代的 Python 包名 — V2 已重命名为 `fractal_curve_vit`。"""

V2_PACKAGE_NAME: str = "fractal_curve_vit"
"""V2 重构后的 Python 包名。"""

V2_SRC_PATH: Path = PROJECT_ROOT / "src"
"""V2 src/ 目录(供 sys.path 注入)。"""


# =============================================================================
# Git worktree 辅助函数
# =============================================================================


def _git(*args: str, cwd: Optional[Path] = None) -> str:
    """运行 git 命令并返回 stdout;失败抛 RuntimeError。"""
    cmd = ["git", *args]
    result = subprocess.run(
        cmd, cwd=cwd, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"git {' '.join(args)} failed (cwd={cwd}):\n{result.stderr}"
        )
    return result.stdout.strip()


def _worktree_already_valid(path: Path) -> bool:
    """判定 path 是否已是合法 git worktree 指向 V1 baseline tag。"""
    if not path.exists():
        return False
    if not (path / ".git").exists() and not (path / "src").exists():
        return False
    try:
        head_sha = _git("rev-parse", "HEAD", cwd=path)
    except RuntimeError:
        return False
    try:
        tag_sha = _git("rev-parse", V1_BASELINE_TAG, cwd=PROJECT_ROOT)
    except RuntimeError:
        return False
    return head_sha == tag_sha


def _ensure_v1_worktree(path: Path) -> Path:
    """惰性确保 V1 baseline git worktree 存在并指向正确 tag。

    - 路径不存在 → `git worktree add <path> <tag>`
    - 路径存在但 head 与 tag 不一致 → 先 `git worktree remove` 再重建
    - 路径存在但 head 已对齐 → 复用

    Raises:
        RuntimeError: 当路径存在且非空,又不在已知 tag 上时(避免误删用户数据)
    """
    if _worktree_already_valid(path):
        return path

    # 路径存在但不合规:清理(避免残留)
    if path.exists():
        if any(path.iterdir()):
            # 非空且不是合规 worktree — 拒绝操作
            try:
                _git("worktree", "remove", "--force", str(path))
            except RuntimeError:
                raise RuntimeError(
                    f"{path} exists with content but is not a valid "
                    f"worktree pointing to {V1_BASELINE_TAG}; refusing to "
                    f"clobber. Set FCV_V1_WORKTREE to a different path."
                )
        else:
            shutil.rmtree(path)

    path.parent.mkdir(parents=True, exist_ok=True)
    _git("worktree", "add", str(path), V1_BASELINE_TAG)
    return path


# =============================================================================
# V1 / V2 sys.path 注入(side-effect,幂等)
# =============================================================================


def _inject_sys_path(path: Path) -> str:
    """把 path 插入 sys.path 头部(若尚未注入);返回字符串绝对路径。

    幂等:同一 path 重复调用只在第一次插入。
    """
    inserted = str(path.resolve())
    if inserted not in sys.path:
        sys.path.insert(0, inserted)
    return inserted


# =============================================================================
# Fixtures: V1 / V2 oracle 加载
# =============================================================================


@pytest.fixture(scope="session")
def v1_worktree_path() -> Path:
    """Session-scoped V1 baseline worktree 路径(惰性创建)。

    路径可通过环境变量 `FCV_V1_WORKTREE` 覆盖;默认在 OS 临时目录。
    """
    import os

    env_path = os.environ.get("FCV_V1_WORKTREE")
    target = Path(env_path) if env_path else V1_WORKTREE_DEFAULT
    try:
        return _ensure_v1_worktree(target)
    except RuntimeError as exc:
        # 只读文件系统或缺少 baseline tag 时无法创建 worktree。
        # V1 对照在此环境不可行，优雅 skip 而非 error。
        pytest.skip(f"V1 baseline worktree unavailable: {exc}")


@pytest.fixture(scope="session")
def v1_sys_path(v1_worktree_path: Path) -> str:
    """Session-scoped: 把 V1 worktree 的 src/ 加入 sys.path。

    Yield: 注入的绝对路径字符串。
    """
    v1_src = v1_worktree_path / "src"
    if not v1_src.exists():
        pytest.skip(
            f"V1 worktree at {v1_worktree_path} has no src/ dir; "
            f"check that {V1_BASELINE_TAG} contains src/."
        )
    return _inject_sys_path(v1_src)


@pytest.fixture(scope="session")
def v2_sys_path() -> str:
    """Session-scoped: 把 V2 src/ 加入 sys.path(幂等)。"""
    if not V2_SRC_PATH.exists():
        pytest.skip(f"V2 src/ not found at {V2_SRC_PATH}")
    return _inject_sys_path(V2_SRC_PATH)


def _import_or_none(dotted: str, package_root: str) -> Optional[Any]:
    """尝试导入 `<package_root>.<dotted>`;失败返回 None 而非抛 ImportError。"""
    full_name = f"{package_root}.{dotted}" if package_root else dotted
    try:
        __import__(full_name)
        return sys.modules[full_name]
    except (ImportError, AttributeError, ModuleNotFoundError):
        return None


@pytest.fixture
def v1_oracle_loader(v1_sys_path: str) -> Callable[[str], Optional[Any]]:
    """工厂 fixture: `loader("core.constants")` → V1 module 或 None。

    返回模块对象;若 V1 不含该模块(如 V2 新增)返回 None,测试侧应 skip。
    """

    def _load(dotted_path: str) -> Optional[Any]:
        return _import_or_none(dotted_path, V1_PACKAGE_NAME)

    return _load


@pytest.fixture
def v2_module_loader(v2_sys_path: str) -> Callable[[str], Optional[Any]]:
    """工厂 fixture: `loader("core.constants")` → V2 module 或 None。

    返回模块对象;若 V2 尚未迁移该模块返回 None,测试侧应 skip。
    """

    def _load(dotted_path: str) -> Optional[Any]:
        return _import_or_none(dotted_path, V2_PACKAGE_NAME)

    return _load


# =============================================================================
# Fixtures: torch 可用性 / 确定性种子 / 阈值常量
# =============================================================================


@pytest.fixture
def torch_available() -> bool:
    """若 torch 已安装返回 True;否则 pytest.skip()。

    所有需要 torch 的 fixture / test 应声明 `torch_available` 依赖,
    保证未安装时优雅跳过而非崩溃。
    """
    try:
        import torch  # noqa: F401  (延迟导入,允许 torch 缺失)
    except ImportError:
        pytest.skip(
            "torch not installed; install with "
            "`uv add torch==2.12.1` to enable review tests."
        )
    return True


@pytest.fixture
def fp32_seed(torch_available: bool) -> int:
    """确定性 FP32 forward seed(对比 V1/V2 时固定随机源)。"""
    return 42


@pytest.fixture
def bf16_seed(torch_available: bool) -> int:
    """确定性 BF16 forward seed(与 FP32 seed 不同以暴露 RNG 顺序 bug)。"""
    return 43


@pytest.fixture
def tolerance_config() -> dict:
    """3D 审查阈值常量 — 测试代码唯一应引用此 fixture。

    Fields:
        FP32_ATOL            = 1e-5    L2 绝对误差上限
        FP32_RTOL            = 1e-5    L2 相对误差上限
        BF16_ATOL            = 1e-3    L2 BF16 绝对误差上限
        BF16_RTOL            = 1e-3    L2 BF16 相对误差上限
        GRAPH_BREAK_MAX      = 0       L3 允许的最大图断裂数
        GRAPH_COUNT_EXPECTED = 1       L3 期望捕获的 Full Graph 数
        SYNC_HIT_MAX         = 0       L4 forward 路径内隐式同步命中上限
    """
    return {
        "FP32_ATOL": 1e-5,
        "FP32_RTOL": 1e-5,
        "BF16_ATOL": 1e-3,
        "BF16_RTOL": 1e-3,
        "GRAPH_BREAK_MAX": 0,
        "GRAPH_COUNT_EXPECTED": 1,
        "SYNC_HIT_MAX": 0,
    }