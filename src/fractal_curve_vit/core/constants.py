"""constants

FractalCurveViT Foundation Layer — Numerical Constants & Static Lookup Tables (T3 SSOT)

本模块集中管理项目的**单一事实源**（Single Source of Truth）：
- 全部公开常量使用 ``typing.Final[...]`` 标注，禁止在下游模块二次定义或重导出
- 全部静态 ``torch.Tensor`` 表通过 ``HilbertTopologyLUT`` 的 ``persistent=False`` buffer 持有
- 严禁 ``lru_cache`` 装饰
"""

from __future__ import annotations

import math
from typing import Final, Optional, Tuple

import torch
import torch.nn as nn


# =============================================================================
# 初始化常量
# =============================================================================

#: 嵌入层与 cls_token 前向缩放标准差
EMBEDDING_INIT_STD: Final[float] = 0.02


# =============================================================================
# 三级变量契约 — 容量与架构常量 (T3)
# =============================================================================

#: 候选池默认最小深度
CAND_MIN_LEVEL_DEFAULT: Final[int] = 1

#: 候选池静态容量最大深度默认上限（340 候选 / 84 内部节点）
CAND_MAX_LEVEL_LIMIT: Final[int] = 4

#: 候选池受控消融覆写上限（仅 override_cand_max_level 使用）
CAND_MAX_LEVEL_OVERRIDE_LIMIT: Final[int] = 5

#: 默认基础分块尺寸（最小分块边长）
DEFAULT_BASE_PATCH_SIZE: Final[int] = 4

#: Cartesian2DRoPE 固定频率基数
ROPE_CARTESIAN_THETA: Final[float] = 100.0

#: RoPE 宏观低频子空间占比
ROPE_MACRO_RATIO: Final[float] = 0.5

#: RoPE 宏观低频频率基准
ROPE_MACRO_BASE: Final[float] = 1000.0

#: RoPE 基础频率基准
ROPE_BASE: Final[float] = 10000.0

#: 注意力与候选选点掩码填充值（FP16 安全）
ATTENTION_MASK_FILL: Final[float] = -1e4

#: 注意力逐头对数温度上界 clamp
ATTN_TAU_MAX: Final[float] = 12.5

#: 多根森林测地 ALiBi 斜率参数初始值（softplus(-4.0) ≈ 0.0181）
TREE_BIAS_ALPHA_INIT: Final[float] = -4.0

#: SwiGLU 默认隐藏维比例
SWIGLU_MLP_RATIO: Final[float] = 8 / 3

#: GELU 默认隐藏维比例
GELU_MLP_RATIO: Final[float] = 4.0

#: Tensor Core 隐藏维对齐基数
TENSOR_CORE_ALIGNMENT: Final[int] = 64


# =============================================================================
# Stage 1 / Stage 2 / Stage 6 / Stage 7 关键 T3 常量
# =============================================================================

#: DivisiveRMS2d 局部均方根分母初始正则项
DIVISIVE_RMS_TAU_INIT: Final[float] = 0.25

#: 树可消解正交 ANOVA 对数信噪比缩放系数
ANOVA_SNR_SCALE: Final[float] = 0.01

#: RegionScorer 自适应低秩球面瓶颈预算（r = min(16, max(1, floor(budget / D)))）
SCORER_RANK_BUDGET: Final[int] = 8192

#: 2D D4 对称 3×3 分数平滑核参数量（单位直流约束消除中心冗余自由度：正交邻 a_1、对角邻 a_2）
D4_SMOOTHER_KERNEL_PARAMS: Final[int] = 2

#: 2D D4 对称平滑核 logit 初始值（sigmoid(-4)/16 ≈ 0.001124，w_0 ≈ 0.991 近似恒等起步且梯度非零）
D4_SMOOTHER_LOGIT_INIT: Final[float] = -4.0

#: 2 步幂等子树 LogMeanExp 回传温度
TREE_DP_TAU: Final[float] = 0.25

#: 差分 softplus 递推前缀包络 Soft-Min 温度
TREE_ENVELOPE_TAU: Final[float] = 0.10

#: RoPE 物理坐标默认解耦网格缩放基准（与 cand_max_capacity 解耦，消除 Uniform/H1SS 与 L4/L5 2× 频率混杂）
ROPE_DEFAULT_GRID_SCALE: Final[float] = 16.0

#: ModelEMA 动态预热分子/分母常数 d_t = min(d, (1 + t) / (10 + t))
EMA_WARMUP_NUMERATOR: Final[float] = 1.0
EMA_WARMUP_DENOMINATOR: Final[float] = 10.0

#: Newton-Bisection 退火起止温度
SPLITTER_TEMP_START: Final[float] = 1.0
SPLITTER_TEMP_END: Final[float] = 0.3

#: 解耦前置 Logistic 探索噪声起止幅度
SPLITTER_NOISE_START: Final[float] = 1.0
SPLITTER_NOISE_END: Final[float] = 0.0

#: Radon-Nikodym 测度池化同伦退火完成进度阈值（progress 达此值时 measure_beta == 1.0）
MEASURE_HOMOTOPY_END: Final[float] = 0.30

#: 训练配方默认权重衰减 / 梯度裁剪范数 / 最小学习率倍率
DEFAULT_WEIGHT_DECAY: Final[float] = 0.05
DEFAULT_MAX_GRAD_NORM: Final[float] = 1.0
DEFAULT_MIN_LR_RATIO: Final[float] = 0.01


# =============================================================================
# 数值稳定性常量 (FP16 / FP32 安全边界)
# =============================================================================

#: 统一数值边界 — FP16 最小正规数 6e-8 的 16× 安全余量
EPS: Final[float] = 1e-6

#: Log 计算安全 epsilon
LOG_EPSILON: Final[float] = EPS

#: 除法安全 epsilon
DIVISION_EPSILON: Final[float] = EPS

#: 概率下界（避免 0 概率参与计算）
PROB_EPSILON: Final[float] = EPS

#: 死梯度范数阈值
DEAD_GRAD_NORM: Final[float] = 1e-8

#: 温度参数下界
TEMPERATURE_MIN: Final[float] = 0.3

#: 梯度钳制边界（FP16）
GRAD_CLAMP_BOUND: Final[float] = 20.0

#: Softplus 输出上界
SCALE_CLAMP_BOUND: Final[float] = 15.0


# =============================================================================
# GradScaler 常量
# =============================================================================

GRAD_SCALER_INIT_SCALE: Final[float] = 2048.0
GRAD_SCALER_GROWTH_INTERVAL: Final[int] = 500
GRAD_SCALER_BACKOFF_FACTOR: Final[float] = 0.5


# =============================================================================
# 覆盖率与预算边界常量
# =============================================================================

K_COVERAGE_BASE: Final[float] = 0.25
K_COVERAGE_MIN: Final[float] = 0.01
K_COVERAGE_MAX_HARD: Final[float] = 0.50
K_ADAPTIVE_REFERENCE_SIZE: Final[int] = 224

#: K 绝对下限（允许 m=0, K=4 短路）
K_MIN_HARD_LIMIT: Final[int] = 4

#: 默认 static_k 派生上限（64 = 4 + 3*20）
K_DEFAULT_CAP: Final[int] = 64

#: K 显存硬上限
K_MAX_HARD_LIMIT: Final[int] = 8192

#: 最低输入分辨率（满足 Hilbert 2 的幂约束）
HMFT_MIN_IMAGE_SIZE: Final[int] = 32

#: HMFT 硬 K 下限
HMFT_K_HARD_GLOBAL_POOL: Final[int] = 8


# =============================================================================
# 静态 8 态完备 D4 Hilbert 查找表（LUT）
# =============================================================================

#: 8 态完备 D4 Hilbert 状态机表（q = (y << 1) | x，与 curve_hilbert.py L=1..6 误差 0/4096）
#: 状态编号: 0:e(x,y), 1:Ref_main(y,x), 2:R_180(1-x,1-y), 3:Ref_anti(1-y,1-x),
#:          4:R_90(1-y,x), 5:Ref_x(x,1-y), 6:R_270(y,1-x), 7:Ref_y(1-x,y)
D4_GEOM_TABLE: Final[torch.Tensor] = torch.tensor(
    [
        [0, 3, 1, 2],
        [0, 1, 3, 2],
        [2, 1, 3, 0],
        [2, 3, 1, 0],
        [1, 0, 2, 3],
        [1, 2, 0, 3],
        [3, 2, 0, 1],
        [3, 0, 2, 1],
    ],
    dtype=torch.long,
)

D4_NEXT_TABLE: Final[torch.Tensor] = torch.tensor(
    [
        [1, 3, 0, 0],
        [0, 1, 2, 1],
        [2, 2, 1, 3],
        [3, 0, 3, 2],
        [4, 7, 4, 5],
        [5, 5, 6, 4],
        [7, 6, 5, 6],
        [6, 4, 7, 7],
    ],
    dtype=torch.long,
)


class HilbertTopologyLUT(nn.Module):
    """8 态 D4 Hilbert 拓扑静态查找表容器（``persistent=False`` buffer）。"""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("d4_next_table", D4_NEXT_TABLE.clone(), persistent=False)
        self.register_buffer("d4_geom_table", D4_GEOM_TABLE.clone(), persistent=False)

    def extra_repr(self) -> str:
        return (
            f"d4_next_table.shape={tuple(self.d4_next_table.shape)}, "
            f"d4_geom_table.shape={tuple(self.d4_geom_table.shape)}"
        )


# =============================================================================
# 变参数函数（不依赖 Tensor，纯数学）
# =============================================================================


def quadtree_node_count(max_level: int) -> int:
    """完全四叉树节点总数 ``(4^{max_level+1} - 1) // 3``（含 level 0 根节点）。"""
    return (4 ** (max_level + 1) - 1) // 3


def compute_max_level(
    image_size: int | Tuple[int, int],
    min_patch_size: int,
    max_level_limit: int = CAND_MAX_LEVEL_LIMIT,
) -> int:
    """可计算的最大图像分形深度（默认上限 ``CAND_MAX_LEVEL_LIMIT = 4``）。"""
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
    """从覆盖率参数计算 ``(K_min, K_max)``。"""
    if token_coverage_max is None:
        n = quadtree_node_count(max_level)
        n_target = int(n * target_ratio)
        k_max = max(K_MIN_HARD_LIMIT, min(K_MAX_HARD_LIMIT, n_target))
        k_min = max(K_MIN_HARD_LIMIT, int(math.ceil(n * token_coverage_min)))
        return (k_min, k_max)

    n = quadtree_node_count(max_level)
    if image_size is not None:
        side = min(image_size) if isinstance(image_size, tuple) else image_size
        scale = math.sqrt(side / K_ADAPTIVE_REFERENCE_SIZE)
    else:
        scale = 1.0
    k_min = max(K_MIN_HARD_LIMIT, int(math.ceil(n * token_coverage_min)))
    k_max = min(K_MAX_HARD_LIMIT, int(math.ceil(n * token_coverage_max * scale)))
    return (k_min, k_max)


def clamp_temperature(
    temperature: float,
    min_val: float = TEMPERATURE_MIN,
) -> float:
    """钳制温度参数到安全范围 ``max(T, TEMPERATURE_MIN)``。"""
    return max(temperature, min_val)


__all__ = [
    "EMBEDDING_INIT_STD",
    "CAND_MIN_LEVEL_DEFAULT",
    "CAND_MAX_LEVEL_LIMIT",
    "CAND_MAX_LEVEL_OVERRIDE_LIMIT",
    "DEFAULT_BASE_PATCH_SIZE",
    "ROPE_CARTESIAN_THETA",
    "ROPE_MACRO_RATIO",
    "ROPE_MACRO_BASE",
    "ROPE_BASE",
    "ATTENTION_MASK_FILL",
    "ATTN_TAU_MAX",
    "TREE_BIAS_ALPHA_INIT",
    "SWIGLU_MLP_RATIO",
    "GELU_MLP_RATIO",
    "TENSOR_CORE_ALIGNMENT",
    "DIVISIVE_RMS_TAU_INIT",
    "ANOVA_SNR_SCALE",
    "SCORER_RANK_BUDGET",
    "D4_SMOOTHER_KERNEL_PARAMS",
    "D4_SMOOTHER_LOGIT_INIT",
    "TREE_DP_TAU",
    "TREE_ENVELOPE_TAU",
    "ROPE_DEFAULT_GRID_SCALE",
    "EMA_WARMUP_NUMERATOR",
    "EMA_WARMUP_DENOMINATOR",
    "SPLITTER_TEMP_START",
    "SPLITTER_TEMP_END",
    "SPLITTER_NOISE_START",
    "SPLITTER_NOISE_END",
    "MEASURE_HOMOTOPY_END",
    "DEFAULT_WEIGHT_DECAY",
    "DEFAULT_MAX_GRAD_NORM",
    "DEFAULT_MIN_LR_RATIO",
    "EPS",
    "LOG_EPSILON",
    "DIVISION_EPSILON",
    "PROB_EPSILON",
    "DEAD_GRAD_NORM",
    "TEMPERATURE_MIN",
    "GRAD_CLAMP_BOUND",
    "SCALE_CLAMP_BOUND",
    "GRAD_SCALER_INIT_SCALE",
    "GRAD_SCALER_GROWTH_INTERVAL",
    "GRAD_SCALER_BACKOFF_FACTOR",
    "K_COVERAGE_BASE",
    "K_COVERAGE_MIN",
    "K_COVERAGE_MAX_HARD",
    "K_ADAPTIVE_REFERENCE_SIZE",
    "K_MIN_HARD_LIMIT",
    "K_DEFAULT_CAP",
    "K_MAX_HARD_LIMIT",
    "HMFT_MIN_IMAGE_SIZE",
    "HMFT_K_HARD_GLOBAL_POOL",
    "D4_GEOM_TABLE",
    "D4_NEXT_TABLE",
    "HilbertTopologyLUT",
    "quadtree_node_count",
    "compute_max_level",
    "compute_k_bounds",
    "clamp_temperature",
]
