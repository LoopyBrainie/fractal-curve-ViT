"""core.contract — 三级变量规范（T1 Schema / T2 集中派生与双阶段守卫）。

依赖边界（严格单向 L1）：
    仅依赖标准库、torch 与 ``fractal_curve_vit.core.constants``，
    不依赖任何 ``models/``、``utils/`` 或 ``training.py`` 模块。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

from fractal_curve_vit.core.constants import (
    CAND_MAX_LEVEL_LIMIT,
    CAND_MAX_LEVEL_OVERRIDE_LIMIT,
    CAND_MIN_LEVEL_DEFAULT,
    DEFAULT_BASE_PATCH_SIZE,
    DEFAULT_MAX_GRAD_NORM,
    DEFAULT_MIN_LR_RATIO,
    DEFAULT_WEIGHT_DECAY,
    GELU_MLP_RATIO,
    HMFT_MIN_IMAGE_SIZE,
    K_COVERAGE_BASE,
    K_DEFAULT_CAP,
    K_MAX_HARD_LIMIT,
    K_MIN_HARD_LIMIT,
    MEASURE_HOMOTOPY_END,
    ROPE_DEFAULT_GRID_SCALE,
    SPLITTER_NOISE_END,
    SPLITTER_NOISE_START,
    SPLITTER_TEMP_END,
    SPLITTER_TEMP_START,
    SWIGLU_MLP_RATIO,
    TENSOR_CORE_ALIGNMENT,
    compute_max_level,
)

SplitterType = Literal["h1ss", "uniform"]
PoolMode = Literal["cls", "measure"]
FFNType = Literal["swiglu", "gelu"]
FrameFiLMMode = Literal["off", "depth_only", "fractal_frame"]

_VALID_SPLITTERS = frozenset({"h1ss", "uniform"})
_VALID_POOL_MODES = frozenset({"cls", "measure"})
_VALID_FFN_TYPES = frozenset({"swiglu", "gelu"})
_VALID_FRAME_FILM_MODES = frozenset({"off", "depth_only", "fractal_frame"})


def _align_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def validate_c4_divisibility(
    topo_dim: int,
    l_active: int,
    *,
    context: str = "topological field",
) -> int:
    """校验 C4 拓扑子空间整除约束并返回 ``dim_per_subspace``。

    要求：``l_active >= 1`` 且 ``topo_dim`` 是 ``2 * l_active`` 的正整数倍。
    """
    if l_active < 1:
        raise ValueError(f"{context}: l_active must be positive, got {l_active}")
    divisor = 2 * l_active
    if topo_dim < divisor or topo_dim % divisor != 0:
        raise ValueError(
            f"C4 violation in {context}: topo_dim={topo_dim} must be a positive multiple of "
            f"2 * l_active = {divisor}"
        )
    return topo_dim // l_active


@dataclass(frozen=True, slots=True)
class FractalViTConfig:
    """T1 外部输入唯一配置对象（最小正交模型规格 + 消融开关 + Gate 4 受控覆写）。"""

    dim: int
    heads: int
    dim_head: int
    num_classes: int
    channels: int = 3
    base_patch_size: int = DEFAULT_BASE_PATCH_SIZE
    depth: int = 12
    dropout: float = 0.0
    drop_path_rate: float = 0.0
    pool: PoolMode = "cls"
    ffn_type: FFNType = "swiglu"
    rope_phys_ratio: float | None = 0.50
    splitter_type: SplitterType = "h1ss"
    use_divisive_rms: bool = False
    use_pyramid_conv: bool = False
    frame_film_mode: FrameFiLMMode = "fractal_frame"
    use_tree_bias: bool = False
    use_attn_measure_bias: bool | None = None
    align_gelu_variance: bool = False
    enable_nan_grad_hooks: bool = False
    # Gate 4 受控消融覆写（默认为 None；非 None 在 derive_static_spec 中校验 T3 硬边界）
    override_mlp_dim: int | None = None
    override_num_tokens_k: int | None = None
    override_cand_max_level: int | None = None
    override_uniform_grid_level: int | None = None
    override_rope_grid_scale: float | None = None

    def __post_init__(self) -> None:
        derive_static_spec(self)


@dataclass(frozen=True, slots=True)
class StaticModelSpec:
    """T2 构造期派生不变量（纯函数由 T1 + T3 导出，下游模块只读使用）。"""

    l_active: int
    phys_dim: int
    topo_dim: int
    dim_per_subspace: int
    mlp_dim: int
    cand_min_level: int
    cand_max_capacity: int
    uniform_grid_level: int | None
    num_candidates_cap: int
    num_internal_cap: int
    static_k: int
    m_budget: int
    rope_grid_scale: float
    use_attn_measure_bias: bool
    drop_path_rates: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class RuntimeDepthSpec:
    """T2 前向运行态派生量（零维 ``torch.long`` 张量）。"""

    l_img_t: torch.Tensor
    active_max_t: torch.Tensor


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """T1 训练超参数与退火策略唯一配置对象。"""

    total_steps: int
    warmup_steps: int = 0
    base_lr: float = 1e-3
    min_lr_ratio: float = DEFAULT_MIN_LR_RATIO
    weight_decay: float = DEFAULT_WEIGHT_DECAY
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM
    ema_decay: float = 0.9998
    override_homotopy_end: float | None = None

    def __post_init__(self) -> None:
        if self.total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {self.total_steps}")
        if self.warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {self.warmup_steps}")
        if self.base_lr <= 0.0:
            raise ValueError(f"base_lr must be > 0, got {self.base_lr}")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if self.max_grad_norm <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {self.max_grad_norm}")
        if not (0.0 <= self.ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in [0, 1), got {self.ema_decay}")
        if self.override_homotopy_end is not None and not (0.0 < self.override_homotopy_end <= 1.0):
            raise ValueError(
                f"override_homotopy_end must be in (0, 1], got {self.override_homotopy_end}"
            )


@dataclass(frozen=True, slots=True)
class TrainStepSchedule:
    """T2 单步训练调度派生量（由 ``derive_step_schedule`` 导出）。"""

    progress: float
    lr_scale: float
    newton_tau: float
    noise_scale: float
    measure_beta: float

    @classmethod
    def canonical_eval(cls) -> "TrainStepSchedule":
        """评估态确定性终态调度（``newton_tau=0.3, noise_scale=0.0, measure_beta=1.0``）。"""
        return cls(
            progress=1.0,
            lr_scale=0.0,
            newton_tau=SPLITTER_TEMP_END,
            noise_scale=SPLITTER_NOISE_END,
            measure_beta=1.0,
        )


def derive_step_schedule(step: int, config: TrainConfig) -> TrainStepSchedule:
    """纯函数 ``T2_step = f_step(step, T1_train, T3)``。"""
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    denom = max(config.total_steps - 1, 1)
    progress = min(1.0, max(0.0, float(step) / float(denom)))

    if config.warmup_steps > 0 and step < config.warmup_steps:
        lr_scale = float(step + 1) / float(config.warmup_steps)
    elif step >= config.total_steps:
        lr_scale = float(config.min_lr_ratio)
    else:
        decay_steps = max(1, config.total_steps - config.warmup_steps)
        decay_prog = float(step - config.warmup_steps) / float(decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * decay_prog))
        lr_scale = float(config.min_lr_ratio + (1.0 - config.min_lr_ratio) * cosine)

    newton_tau = SPLITTER_TEMP_START + (SPLITTER_TEMP_END - SPLITTER_TEMP_START) * progress
    noise_scale = SPLITTER_NOISE_START + (SPLITTER_NOISE_END - SPLITTER_NOISE_START) * progress
    homotopy_end = (
        MEASURE_HOMOTOPY_END
        if config.override_homotopy_end is None
        else config.override_homotopy_end
    )
    measure_beta = min(1.0, progress / homotopy_end)
    return TrainStepSchedule(
        progress=progress,
        lr_scale=lr_scale,
        newton_tau=float(newton_tau),
        noise_scale=float(noise_scale),
        measure_beta=float(measure_beta),
    )


def derive_static_spec(config: FractalViTConfig) -> StaticModelSpec:
    """纯函数 ``T2_static = f_static(T1, T3)``，构造期唯一校验与派生源。"""
    cand_min = CAND_MIN_LEVEL_DEFAULT
    max_cand_default = CAND_MAX_LEVEL_LIMIT
    max_cand_override = CAND_MAX_LEVEL_OVERRIDE_LIMIT

    if config.dim < 1 or config.heads < 1 or config.dim_head < 1 or config.num_classes < 1:
        raise ValueError(
            "dim, heads, dim_head, and num_classes must all be positive, got "
            f"dim={config.dim}, heads={config.heads}, "
            f"dim_head={config.dim_head}, num_classes={config.num_classes}"
        )
    if config.channels < 1:
        raise ValueError(f"channels must be positive, got {config.channels}")

    patch = config.base_patch_size
    max_patch = HMFT_MIN_IMAGE_SIZE // (1 << cand_min)
    if patch < 1 or (patch & (patch - 1)) != 0:
        raise ValueError(f"base_patch_size must be a power of 2, got {patch}")
    if patch > max_patch:
        raise ValueError(
            f"base_patch_size ({patch}) exceeds maximum {max_patch} required for "
            f"HMFT_MIN_IMAGE_SIZE={HMFT_MIN_IMAGE_SIZE} and cand_min_level={cand_min}"
        )

    if config.depth < 0:
        raise ValueError(f"depth must be non-negative, got {config.depth}")
    if not (0.0 <= config.dropout < 1.0):
        raise ValueError(f"dropout must be in [0, 1), got {config.dropout}")
    if not (0.0 <= config.drop_path_rate < 1.0):
        raise ValueError(f"drop_path_rate must be in [0, 1), got {config.drop_path_rate}")
    if config.pool not in _VALID_POOL_MODES:
        raise ValueError(f"pool must be one of {sorted(_VALID_POOL_MODES)}, got {config.pool!r}")
    if config.ffn_type not in _VALID_FFN_TYPES:
        raise ValueError(
            f"ffn_type must be one of {sorted(_VALID_FFN_TYPES)}, got {config.ffn_type!r}"
        )
    if config.splitter_type not in _VALID_SPLITTERS:
        raise ValueError(
            f"splitter_type must be one of {sorted(_VALID_SPLITTERS)}, got {config.splitter_type!r}"
        )
    if config.frame_film_mode not in _VALID_FRAME_FILM_MODES:
        raise ValueError(
            f"frame_film_mode must be one of {sorted(_VALID_FRAME_FILM_MODES)}, "
            f"got {config.frame_film_mode!r}"
        )

    # 1. splitter_type × override_* 互斥与 T3 硬边界校验（先派生 l_active 供 C4 使用）
    if config.splitter_type == "uniform":
        if config.override_num_tokens_k is not None:
            raise ValueError("override_num_tokens_k is forbidden when splitter_type='uniform'")
        if config.override_cand_max_level is not None:
            raise ValueError("override_cand_max_level is forbidden when splitter_type='uniform'")
        grid_lv = (
            max_cand_default
            if config.override_uniform_grid_level is None
            else config.override_uniform_grid_level
        )
        if not (1 <= grid_lv <= max_cand_override):
            raise ValueError(
                f"override_uniform_grid_level={grid_lv} must be in [1, {max_cand_override}]"
            )
        uniform_grid_level: int | None = grid_lv
        cand_max_capacity = grid_lv
        l_active = grid_lv
        num_candidates_cap = 1 << (2 * grid_lv)
        num_internal_cap = 0
        static_k = num_candidates_cap
    else:
        if config.override_uniform_grid_level is not None:
            raise ValueError(
                "override_uniform_grid_level is only valid when splitter_type='uniform'"
            )
        uniform_grid_level = None
        cand_max_capacity = (
            max_cand_default
            if config.override_cand_max_level is None
            else config.override_cand_max_level
        )
        if not (cand_min <= cand_max_capacity <= max_cand_override):
            raise ValueError(
                f"override_cand_max_level={cand_max_capacity} must be in "
                f"[{cand_min}, {max_cand_override}]"
            )
        l_active = cand_max_capacity
        num_candidates_cap = sum(
            1 << (2 * lv) for lv in range(cand_min, cand_max_capacity + 1)
        )
        num_internal_cap = sum(
            1 << (2 * lv) for lv in range(cand_min, cand_max_capacity)
        )
        max_leaves = 1 << (2 * cand_max_capacity)
        if config.override_num_tokens_k is None:
            raw_k = min(K_DEFAULT_CAP, max_leaves)
            # 向下对齐至 K = 4 + 3m
            static_k = 4 + ((max(raw_k, K_MIN_HARD_LIMIT) - 4) // 3) * 3
            static_k = max(K_MIN_HARD_LIMIT, min(static_k, max_leaves))
        else:
            k_min = K_MIN_HARD_LIMIT
            k_max = min(K_MAX_HARD_LIMIT, max_leaves)
            if not (k_min <= config.override_num_tokens_k <= k_max):
                raise ValueError(
                    f"override_num_tokens_k={config.override_num_tokens_k} must be in "
                    f"[{k_min}, {k_max}]"
                )
            static_k = config.override_num_tokens_k

    if (static_k - 4) % 3 != 0:
        raise ValueError(
            f"Constructive quadtree requires (K - 4) % 3 == 0, got K={static_k}"
        )
    m_budget = (static_k - 4) // 3

    # 2. RoPE 维度拆分（rope_phys_ratio）与 C4 校验
    ratio = config.rope_phys_ratio
    if ratio is None:
        phys_dim, topo_dim, dim_per_subspace = 0, 0, 0
    else:
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"rope_phys_ratio must be in [0.0, 1.0] or None, got {ratio}")
        if ratio == 1.0:
            phys_dim, topo_dim, dim_per_subspace = config.dim_head, 0, 0
            if phys_dim < 4 or phys_dim % 4 != 0:
                raise ValueError(
                    "rope_phys_ratio=1.0 requires dim_head to be a positive multiple of 4, "
                    f"got {config.dim_head}"
                )
        elif ratio == 0.0:
            phys_dim, topo_dim = 0, config.dim_head
            dim_per_subspace = validate_c4_divisibility(
                topo_dim, l_active, context="ManifoldNativeAttention.topo"
            )
        else:
            phys_dim = int(round(config.dim_head * ratio))
            topo_dim = config.dim_head - phys_dim
            if phys_dim < 4 or phys_dim % 4 != 0:
                raise ValueError(
                    "dual rope requires physical field dim to be a positive multiple of 4, "
                    f"got {phys_dim} (dim_head={config.dim_head}, rope_phys_ratio={ratio})"
                )
            dim_per_subspace = validate_c4_divisibility(
                topo_dim, l_active, context="ManifoldNativeAttention.dual"
            )

    # 3. Gate 4: override_mlp_dim 派生与校验（禁止静默向上对齐）
    if config.override_mlp_dim is None:
        if config.ffn_type == "swiglu":
            mlp_dim = _align_up(int(config.dim * SWIGLU_MLP_RATIO), TENSOR_CORE_ALIGNMENT)
        else:
            mlp_dim = int(config.dim * GELU_MLP_RATIO)
    else:
        if config.override_mlp_dim < 1:
            raise ValueError(
                f"override_mlp_dim must be positive, got {config.override_mlp_dim}"
            )
        if config.ffn_type == "swiglu" and config.override_mlp_dim % TENSOR_CORE_ALIGNMENT != 0:
            raise ValueError(
                f"SwiGLU override_mlp_dim={config.override_mlp_dim} must be a multiple of "
                f"TENSOR_CORE_ALIGNMENT={TENSOR_CORE_ALIGNMENT}"
            )
        mlp_dim = config.override_mlp_dim

    # 4. Gate 4: override_rope_grid_scale 校验与解耦派生（默认统一 ROPE_DEFAULT_GRID_SCALE = 16.0）
    if config.override_rope_grid_scale is None:
        rope_grid_scale = float(ROPE_DEFAULT_GRID_SCALE)
    else:
        if not (
            math.isfinite(config.override_rope_grid_scale)
            and config.override_rope_grid_scale > 0.0
        ):
            raise ValueError(
                f"override_rope_grid_scale must be finite and > 0, got {config.override_rope_grid_scale}"
            )
        rope_grid_scale = float(config.override_rope_grid_scale)

    # 5. use_attn_measure_bias 默认随 pool="measure" 联动开启，pool="cls" 默认关闭
    use_attn_measure_bias = (
        (config.pool == "measure")
        if config.use_attn_measure_bias is None
        else bool(config.use_attn_measure_bias)
    )

    # 6. DropPath 线性递增序列
    if config.depth == 0:
        drop_path_rates: tuple[float, ...] = ()
    elif config.depth == 1:
        drop_path_rates = (0.0,)
    else:
        drop_path_rates = tuple(
            config.drop_path_rate * i / (config.depth - 1) for i in range(config.depth)
        )

    return StaticModelSpec(
        l_active=l_active,
        phys_dim=phys_dim,
        topo_dim=topo_dim,
        dim_per_subspace=dim_per_subspace,
        mlp_dim=mlp_dim,
        cand_min_level=cand_min,
        cand_max_capacity=cand_max_capacity,
        uniform_grid_level=uniform_grid_level,
        num_candidates_cap=num_candidates_cap,
        num_internal_cap=num_internal_cap,
        static_k=static_k,
        m_budget=m_budget,
        rope_grid_scale=rope_grid_scale,
        use_attn_measure_bias=use_attn_measure_bias,
        drop_path_rates=drop_path_rates,
    )


def derive_runtime_depth(
    height: int,
    width: int,
    base_patch_size: int,
    static_spec: StaticModelSpec,
    device: torch.device,
) -> RuntimeDepthSpec:
    """纯函数 ``T2_runtime = f_runtime(images.shape, T1, T3)``。

    除单条输入下界守卫 ``min(height, width) < HMFT_MIN_IMAGE_SIZE`` 外，
    以设备端零维 ``torch.long`` 张量返回运行态深度，无依赖 ``(H, W)`` 的 Python 分支。
    """
    min_side = min(height, width)
    if min_side < HMFT_MIN_IMAGE_SIZE:
        raise ValueError(
            f"Input image min side ({min_side}) < HMFT_MIN_IMAGE_SIZE ({HMFT_MIN_IMAGE_SIZE})"
        )
    upper = (
        static_spec.uniform_grid_level
        if static_spec.uniform_grid_level is not None
        else static_spec.cand_max_capacity
    )
    l_img_val = min(
        upper,
        compute_max_level(
            (height, width),
            base_patch_size,
            max_level_limit=upper,
        ),
    )
    l_img_t = torch.tensor(l_img_val, dtype=torch.long, device=device)
    active_max_t = l_img_t.clamp(min=static_spec.cand_min_level, max=upper)
    return RuntimeDepthSpec(l_img_t=l_img_t, active_max_t=active_max_t)


def vit_baseline_config(
    dim: int,
    heads: int,
    dim_head: int,
    num_classes: int,
    *,
    channels: int = 3,
    base_patch_size: int = DEFAULT_BASE_PATCH_SIZE,
    depth: int = 12,
    override_uniform_grid_level: int | None = None,
    override_mlp_dim: int | None = None,
    override_rope_grid_scale: float | None = None,
    rope_phys_ratio: float | None = 1.0,
    ffn_type: FFNType = "swiglu",
    use_divisive_rms: bool = False,
    use_pyramid_conv: bool = False,
    frame_film_mode: FrameFiLMMode = "off",
    use_tree_bias: bool = False,
    use_attn_measure_bias: bool | None = False,
    align_gelu_variance: bool = False,
    drop_path_rate: float = 0.0,
    dropout: float = 0.0,
) -> FractalViTConfig:
    """Track A 同壳 2 幂均匀网格基线预设（默认 ``rope_phys_ratio=1.0``，带物理 2D RoPE）。"""
    return FractalViTConfig(
        dim=dim,
        heads=heads,
        dim_head=dim_head,
        num_classes=num_classes,
        channels=channels,
        base_patch_size=base_patch_size,
        depth=depth,
        pool="cls",
        dropout=dropout,
        drop_path_rate=drop_path_rate,
        ffn_type=ffn_type,
        rope_phys_ratio=rope_phys_ratio,
        splitter_type="uniform",
        use_divisive_rms=use_divisive_rms,
        use_pyramid_conv=use_pyramid_conv,
        frame_film_mode=frame_film_mode,
        use_tree_bias=use_tree_bias,
        use_attn_measure_bias=use_attn_measure_bias,
        align_gelu_variance=align_gelu_variance,
        enable_nan_grad_hooks=False,
        override_mlp_dim=override_mlp_dim,
        override_uniform_grid_level=override_uniform_grid_level,
        override_rope_grid_scale=override_rope_grid_scale,
    )


def fractal_vit_config(
    dim: int,
    heads: int,
    dim_head: int,
    num_classes: int,
    *,
    channels: int = 3,
    base_patch_size: int = DEFAULT_BASE_PATCH_SIZE,
    depth: int = 12,
    override_mlp_dim: int | None = None,
    override_cand_max_level: int | None = None,
    override_num_tokens_k: int | None = None,
    override_rope_grid_scale: float | None = None,
    splitter_type: SplitterType = "h1ss",
    rope_phys_ratio: float | None = 0.50,
    pool: PoolMode = "cls",
    ffn_type: FFNType = "swiglu",
    use_divisive_rms: bool = False,
    use_pyramid_conv: bool = False,
    frame_film_mode: FrameFiLMMode = "fractal_frame",
    use_tree_bias: bool = False,
    use_attn_measure_bias: bool | None = None,
    align_gelu_variance: bool = False,
    drop_path_rate: float = 0.0,
    dropout: float = 0.0,
    enable_nan_grad_hooks: bool = False,
) -> FractalViTConfig:
    """完整 ``FractalCurveViT`` 实验预设。"""
    return FractalViTConfig(
        dim=dim,
        heads=heads,
        dim_head=dim_head,
        num_classes=num_classes,
        channels=channels,
        base_patch_size=base_patch_size,
        depth=depth,
        pool=pool,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
        ffn_type=ffn_type,
        rope_phys_ratio=rope_phys_ratio,
        splitter_type=splitter_type,
        use_divisive_rms=use_divisive_rms,
        use_pyramid_conv=use_pyramid_conv,
        frame_film_mode=frame_film_mode,
        use_tree_bias=use_tree_bias,
        use_attn_measure_bias=use_attn_measure_bias,
        align_gelu_variance=align_gelu_variance,
        enable_nan_grad_hooks=enable_nan_grad_hooks,
        override_mlp_dim=override_mlp_dim,
        override_num_tokens_k=override_num_tokens_k,
        override_cand_max_level=override_cand_max_level,
        override_rope_grid_scale=override_rope_grid_scale,
    )


__all__ = [
    "FFNType",
    "FractalViTConfig",
    "FrameFiLMMode",
    "PoolMode",
    "RuntimeDepthSpec",
    "SplitterType",
    "StaticModelSpec",
    "TrainConfig",
    "TrainStepSchedule",
    "derive_runtime_depth",
    "derive_static_spec",
    "derive_step_schedule",
    "fractal_vit_config",
    "validate_c4_divisibility",
    "vit_baseline_config",
]
