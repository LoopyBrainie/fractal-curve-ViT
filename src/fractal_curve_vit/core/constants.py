"""constants

FractalCurveViT Foundation Layer — Numerical Constants & Static Lookup Tables

数学形式化
============

本模块集中管理项目的**单一事实源**（Single Source of Truth）：

1. **数值边界常量** — FP16 / FP32 安全阈值、Logits 钳制、梯度钳制
2. **拓扑常量** — 温度退火、覆盖率自适应、HMFT 硬约束
3. **几何变参数函数** — quadtree 节点数、自适应 K 边界、温度钳制
4. **静态 Hilbert LUT** — GEOM_MAP_TABLE / NEXT_DIR_TABLE 显式注册为 Tensor Buffer

**重构核心契约**：
- 全部 torch.Tensor 静态表 → 显式 register_buffer，设备迁移零额外代码
- 严禁 lru_cache 装饰（详见 MODULE_REFACTOR_DECISIONS.md）
- clamp_temperature docstring 与实际值统一为 0.3（修正旧仓库历史错误）
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


# =============================================================================
# 初始化常量
# =============================================================================

#: 嵌入层权重初始化标准差
EMBEDDING_INIT_STD: float = 0.02


# =============================================================================
# 注意力缩放常量
# =============================================================================

#: Hilbert 路径偏置缩放因子 — B_hilbert_eff = B_hilbert * 1.0 * √d_k
HILBERT_BIAS_SCALE: float = 1.0

#: 层级偏置缩放因子 — B_level_eff = B_level * 1.0 * √d_k
LEVEL_BIAS_SCALE: float = 1.0


# =============================================================================
# Splitter 温度常量
# =============================================================================

#: Gumbel-Softmax 起始温度 T_start
SPLITTER_TEMP_START: float = 1.0

#: Gumbel-Softmax 终止温度 T_end
#: 数学: τ=0.3 时梯度强度 ≈ 3.3（有效梯度），保持温度与 TEMPERATURE_MIN 一致
SPLITTER_TEMP_END: float = 0.3

#: 温度退火调度策略 — 'linear'（已移除 cosine，缺乏理论依据）
SPLITTER_TEMP_SCHEDULE: str = "linear"


# =============================================================================
# 数值稳定性常量 (FP16 / FP32 安全边界)
# =============================================================================

#: 统一数值边界 — FP16 最小正规数 6e-8 的 16× 安全余量
EPS: float = 1e-6

#: Gumbel 采样 uniform clamp — 与 EPS 统一
GUMBEL_EPSILON: float = EPS

#: Log 计算安全 epsilon
LOG_EPSILON: float = EPS

#: 除法安全 epsilon
DIVISION_EPSILON: float = EPS

#: 概率下界（避免 0 概率参与计算）
PROB_EPSILON: float = EPS

#: 形状归一化 epsilon（norm = ||f|| + ε 防止除零）
SHAPE_NORM_EPSILON: float = EPS

#: 温度参数下界（Gumbel-Softmax / Top-K）
#: 数学: T < 0.1 时 softmax 梯度趋近于 0；T = 0.3 时梯度 ≈ 1/τ = 3.3
#: 修正历史 docstring 错误：旧仓库 clamp_temperature docstring 误写 0.4,
#: 实际代码与 TEMPERATURE_MIN 常量均为 0.3
TEMPERATURE_MIN: float = 0.3


# =============================================================================
# FP16 Clamp 边界常量
# =============================================================================

#: Logits 钳制边界（Attention / Gumbel logits）
#: 数学: softmax(x > 10) ≈ 0.99995（梯度 ≈ 5e-5，仍有效）
#: FP16 安全: 10 << 65504（~6500× 安全余量）
LOGIT_CLAMP_BOUND: float = 10.0

#: 梯度钳制边界（FP16）
#: 数学: P(|grad| > 20) ≈ 10⁻⁶ << 4.5%
#: FP16 安全: 20 << 65504（~3200× 安全余量）
GRAD_CLAMP_BOUND: float = 20.0

#: Softplus 输出上界
#: 数学: softplus(15) ≈ 1.0e-6（覆盖 99.99% 实际输出范围）
SCALE_CLAMP_BOUND: float = 15.0


# =============================================================================
# 动态梯度裁剪常量
# =============================================================================

#: 基准学习率（动态裁剪基准）
GRAD_CLIP_BASE_LR: float = 3e-4

#: 基准范数（对应 base_lr 的标准裁剪阈值）
GRAD_CLIP_BASE_NORM: float = 1.0

#: 范数下限（防止裁剪过松）
GRAD_CLIP_MIN_NORM: float = 0.5

#: 范数上限（防止裁剪过紧）
GRAD_CLIP_MAX_NORM: float = 2.0


# =============================================================================
# 覆盖率自适应常量
# =============================================================================

#: 基准覆盖率（224×224 图像目标采样率 β₀ = 0.25）
K_COVERAGE_BASE: float = 0.25

#: 最小覆盖率（防止欠采样）
K_COVERAGE_MIN: float = 0.01

#: 最大覆盖率硬上限（防止大分辨率 OOM）
K_COVERAGE_MAX_HARD: float = 0.50

#: 覆盖率自适应参考尺寸
K_ADAPTIVE_REFERENCE_SIZE: int = 224

#: K 绝对下限（保证 Hilbert 局部性）
K_MIN_HARD_LIMIT: int = 8

#: K 显存硬上限（防止 OOM）
K_MAX_HARD_LIMIT: int = 8192


# =============================================================================
# HMFT v1.3 STANDARD 常量
# =============================================================================

#: Multi-Block HMFT 5-bin learnable h block sizes
HMFT_BLOCK_SIZES: Tuple[int, ...] = (8, 16, 32, 64, 128)

#: HMFT 硬 K（A5 公理：所有 K 引用统一到此常量）
HMFT_K_HARD_GLOBAL_POOL: int = 8

#: HMFT soft 配额（未来扩展，保留语义以区分 hard/soft 路径）
HMFT_K_SOFT_BUDGET: int = 8

#: HMFT 最低输入分辨率（满足 K=8 硬约束 + Hilbert 2 的幂约束）
HMFT_MIN_IMAGE_SIZE: int = 32

#: 文档 §7.1 核对过的参数量质检目标。不是模型结构公式。
MAMBA_LITE_PARAMS_TARGET: int = 44_000_000

#: 文档 §1.8.4 的具名常量。只有数值，没有计算规则。
POLAR_VORONOI_SIGMA_FINAL: float = 0.7
POLAR_VORONOI_EPOCH_SOFT_START: int = 5
POLAR_VORONOI_EPOCH_FULL: int = 16
POLAR_VORONOI_WBA64_BOUNDARY: float = 2.55
EAHBP_BLOCK_SIZE: int = 16
R12_LAMBDA_TREE: float = 0.10
R12_LAMBDA_SKEW: float = 0.10

#: A4 树一致性软约束的开关与熵权重。损失公式不在指导文档中，这里只保留常量。
LEARNABLE_QUOTA_ENABLED: bool = True
QUOTA_ENTROPY_WEIGHT: float = 0.1


# =============================================================================
# 静态 Hilbert 曲线查找表（LUT）
# =============================================================================
# 这些表在 core/levels_info.py:497-531 的 C+ RoPE 方向状态计算和
# layers/embeddings/fractal_rope.py 的旋转角度计算中使用。
# 集中到 core/constants.py 实现单一事实源：
#  - 替代散落在两个模块的副本
#  - 替代旧仓库基于 lru_cache 的 Python 包装（违反 Dynamo 兼容）
#  - 通过 HilbertTopologyLUT 显式 register_buffer，设备迁移零成本

#: Hilbert 方向状态递推表 NEXT_DIR_TABLE[d_{l-1}, q_{l-1}] → d_l
#: 数学: d_0 = 0 (Up); d_l = NEXT_DIR_TABLE[d_{l-1}, q_{l-1}]  for l >= 1
#: dtype=torch.long — 索引 0/1/2/3 对应 Up/Right/Down/Left
NEXT_DIR_TABLE: torch.Tensor = torch.tensor(
    [
        [1, 0, 3, 2],  # Parent Up (0):    q0→Right, q1→Up,    q2→Left,  q3→Down
        [0, 1, 2, 3],  # Parent Right (1): q0→Up,    q1→Right, q2→Down,  q3→Left
        [3, 2, 1, 0],  # Parent Down (2):  q0→Left,  q1→Down,  q2→Right, q3→Up
        [2, 3, 0, 1],  # Parent Left (3):  q0→Up,    q1→Left,  q2→Down,  q3→Right
    ],
    dtype=torch.long,
)

#: 几何重映射表 GEOM_MAP_TABLE[dir, q] → std_quadrant
#: 数学: 局部保序性 — 相邻象限角度差为 π/2（格雷码重映射）
#: dtype=torch.long — 几何映射序号 0/1/2/3 对应物理标准象限
GEOM_MAP_TABLE: torch.Tensor = torch.tensor(
    [
        [0, 1, 2, 3],  # Up 方向:   标准 Z-序
        [2, 0, 3, 1],  # Right 方向: 顺时针 90° + 翻转
        [3, 2, 1, 0],  # Down 方向:  180° 旋转
        [1, 3, 0, 2],  # Left 方向:  逆时针 90° + 翻转
    ],
    dtype=torch.long,
)


class HilbertTopologyLUT(nn.Module):
    """Hilbert 拓扑静态查找表的 nn.Module 容器。

    集中注册 GEOM_MAP_TABLE 和 NEXT_DIR_TABLE 为 persistent=False buffer：

    - **persistent=False** — 不参与 state_dict 序列化（静态查找表永远不变）
    - **register_buffer 语义** — model.to(device) 自动迁移，零额外代码
    - **零 LRU Cache** — 旧仓库使用 _dynamo_safe_lru_cache 装饰 levels_info
      中的 Python 函数，引入 Dynamo 兼容风险；本类直接持有 module-level Tensor
    - **零 Python 字典查找** — 旧实现 geom_map_table[dir, q] 为 Python 字典
      触发图断裂；本实现 tensor[dirs, quads] 是 torch.compile 原生索引

    数学契约
    ----------
    - NEXT_DIR_TABLE[d_{l-1}, q_{l-1}] → d_l ∈ Z+，等价于 Hilbert 曲线
      旋转/镜像的递推状态机
    - GEOM_MAP_TABLE[dir, q] → std_quadrant ∈ Z+，保证局部保序性
    - 两个表 dtype=torch.long，shape=[4, 4]
    """

    def __init__(self) -> None:
        super().__init__()
        # 使用 module-level 常量作为 buffer 源；persistent=False 避免序列化
        self.register_buffer(
            "next_dir_table", NEXT_DIR_TABLE.clone(), persistent=False
        )
        self.register_buffer(
            "geom_map_table", GEOM_MAP_TABLE.clone(), persistent=False
        )

    def extra_repr(self) -> str:
        return (
            f"next_dir_table.shape={tuple(self.next_dir_table.shape)}, "
            f"geom_map_table.shape={tuple(self.geom_map_table.shape)}"
        )


# =============================================================================
# 变参数函数（不依赖 Tensor，纯数学）
# =============================================================================


def quadtree_node_count(max_level: int) -> int:
    """完全四叉树节点总数（Single Source of Truth）。

    数学形式化
    ----------
        N = Σ_{d=0}^{max_level} 4^d
          = (4^{max_level+1} - 1) / 3

    推导：几何级数前 max_level + 1 项求和
        S = a_0 · (r^n - 1) / (r - 1)
          = 1 · (4^{max_level+1} - 1) / (4 - 1)
          = (4^{max_level+1} - 1) / 3

    Args:
        max_level: 四叉树最大深度 d ∈ {0, 1, 2, ...}

    Returns:
        节点总数 N（int，整除）

    Examples:
        >>> quadtree_node_count(0)
        1
        >>> quadtree_node_count(4)
        341  # 1 + 4 + 16 + 64 + 256
        >>> quadtree_node_count(8)
        87381  # (4^9 - 1) // 3
    """
    return (4 ** (max_level + 1) - 1) // 3


def compute_max_level(
    image_size: int | Tuple[int, int],
    min_patch_size: int,
    max_level_limit: int = 8,
) -> int:
    """可计算的最大图像分形深度（命名规范：max_level）。

    最终公式（源 depth_utils 实现为准；docs/02 的 floor 是陈旧错误）::

        L = min(max_level_limit, max(0, ceil(log2(min(H, W) / min_patch_size))))

    非方形取短边；min_dim < min_patch 时为 0；min_patch_size 必须为正。
    """
    if min_patch_size <= 0:
        raise ValueError(f"min_patch_size must be positive, got {min_patch_size}")
    side = min(image_size) if isinstance(image_size, tuple) else image_size
    if side < min_patch_size:
        return 0
    depth = int(math.ceil(math.log2(side / min_patch_size)))
    return min(max_level_limit, max(0, depth))


def compute_k_bounds(
    max_level: int,
    token_coverage_min: float,
    token_coverage_max: Optional[float] = None,
    image_size: Optional[int | Tuple[int, int]] = None,
    target_ratio: float = 0.5,
) -> Tuple[int, int]:
    """从覆盖率参数计算 K_min 和 K_max。

    数学形式化
    ----------
        N = quadtree_node_count(max_level)
        scale = sqrt(min(H, W) / 224)  # 矩形输入取短边
        K_min = max(K_MIN_HARD_LIMIT, ceil(N × coverage_min))
        K_max = min(K_MAX_HARD_LIMIT, ceil(N × coverage_max × scale))

    Args:
        max_level: 四叉树最大深度
        token_coverage_min: 最小覆盖率 α
        token_coverage_max: 最大覆盖率 β（已废弃，使用 target_ratio 替代）
        image_size: 输入图像尺寸（用于 scale 计算）
        target_ratio: L1 相对目标分裂率 [0, 1]

    Returns:
        (K_min, K_max) 元组
    """
    # 兼容旧 API：token_coverage_max 为 None 时使用 target_ratio
    if token_coverage_max is None:
        N = quadtree_node_count(max_level)
        N_target = int(N * target_ratio)
        K_max = max(K_MIN_HARD_LIMIT, min(K_MAX_HARD_LIMIT, N_target))
        K_min = max(K_MIN_HARD_LIMIT, int(math.ceil(N * token_coverage_min)))
        return (K_min, K_max)

    N = quadtree_node_count(max_level)

    if image_size is not None:
        side = min(image_size) if isinstance(image_size, tuple) else image_size
        scale = math.sqrt(side / K_ADAPTIVE_REFERENCE_SIZE)
    else:
        scale = 1.0

    K_min = max(K_MIN_HARD_LIMIT, int(math.ceil(N * token_coverage_min)))
    K_max = min(K_MAX_HARD_LIMIT, int(math.ceil(N * token_coverage_max * scale)))

    return (K_min, K_max)


def clamp_temperature(
    temperature: float,
    min_val: float = TEMPERATURE_MIN,
) -> float:
    """钳制温度参数到安全范围（梯度无损版本）。

    数学形式化
    ----------
        T_safe = max(T, min_val)
        softmax 梯度: ∂p/∂z ≈ p × (1-p) / T
        T >= TEMPERATURE_MIN (= 0.3) 确保梯度强度 ≈ 3.3

    修正历史 docstring 错误：旧仓库此函数 docstring 误写
    default TEMPERATURE_MIN = 0.4，实际代码与 TEMPERATURE_MIN 常量
    均为 0.3。本版本 docstring 与实际一致。

    Args:
        temperature: 原始温度值
        min_val: 最小安全温度（默认 TEMPERATURE_MIN = 0.3）

    Returns:
        钳制后的安全温度值
    """
    return max(temperature, min_val)


def splitter_temperature(
    progress: float | torch.Tensor,
    start: float = SPLITTER_TEMP_START,
    end: float = SPLITTER_TEMP_END,
) -> torch.Tensor:
    """线性退火 ``T = start + (end - start) * t``，再钳到温度下界。"""
    step = torch.as_tensor(progress, dtype=torch.float32).clamp(0.0, 1.0)
    scheduled = start + (end - start) * step
    return scheduled.clamp(min=TEMPERATURE_MIN)


def dynamic_grad_clip_norm(
    current_lr: float | torch.Tensor,
    base_lr: float | torch.Tensor = GRAD_CLIP_BASE_LR,
) -> torch.Tensor:
    """``clip_norm = BASE_NORM * (current_lr / base_lr)``，再钳到 ``[0.5, 2]``。"""
    learning_rate = torch.as_tensor(current_lr, dtype=torch.float32)
    base = torch.as_tensor(base_lr, dtype=learning_rate.dtype, device=learning_rate.device)
    scaled = GRAD_CLIP_BASE_NORM * (learning_rate / base)
    return scaled.clamp(GRAD_CLIP_MIN_NORM, GRAD_CLIP_MAX_NORM)


# =============================================================================
# 模块导出
# =============================================================================

__all__ = [
    # 初始化
    "EMBEDDING_INIT_STD",
    # 注意力缩放
    "HILBERT_BIAS_SCALE",
    "LEVEL_BIAS_SCALE",
    # 温度
    "SPLITTER_TEMP_START",
    "SPLITTER_TEMP_END",
    "SPLITTER_TEMP_SCHEDULE",
    "TEMPERATURE_MIN",
    # 数值边界
    "EPS",
    "GUMBEL_EPSILON",
    "LOG_EPSILON",
    "DIVISION_EPSILON",
    "PROB_EPSILON",
    "SHAPE_NORM_EPSILON",
    "LOGIT_CLAMP_BOUND",
    "GRAD_CLAMP_BOUND",
    "SCALE_CLAMP_BOUND",
    # 梯度裁剪
    "GRAD_CLIP_BASE_LR",
    "GRAD_CLIP_BASE_NORM",
    "GRAD_CLIP_MIN_NORM",
    "GRAD_CLIP_MAX_NORM",
    # 覆盖率
    "K_COVERAGE_BASE",
    "K_COVERAGE_MIN",
    "K_COVERAGE_MAX_HARD",
    "K_ADAPTIVE_REFERENCE_SIZE",
    "K_MIN_HARD_LIMIT",
    "K_MAX_HARD_LIMIT",
    # HMFT STANDARD
    "HMFT_BLOCK_SIZES",
    "HMFT_K_HARD_GLOBAL_POOL",
    "HMFT_K_SOFT_BUDGET",
    "HMFT_MIN_IMAGE_SIZE",
    "MAMBA_LITE_PARAMS_TARGET",
    "POLAR_VORONOI_SIGMA_FINAL",
    "POLAR_VORONOI_EPOCH_SOFT_START",
    "POLAR_VORONOI_EPOCH_FULL",
    "POLAR_VORONOI_WBA64_BOUNDARY",
    "EAHBP_BLOCK_SIZE",
    "R12_LAMBDA_TREE",
    "R12_LAMBDA_SKEW",
    "LEARNABLE_QUOTA_ENABLED",
    "QUOTA_ENTROPY_WEIGHT",
    # LUT
    "GEOM_MAP_TABLE",
    "NEXT_DIR_TABLE",
    "HilbertTopologyLUT",
    # 函数
    "quadtree_node_count",
    "compute_max_level",
    "compute_k_bounds",
    "clamp_temperature",
    "dynamic_grad_clip_norm",
    "splitter_temperature",
]
