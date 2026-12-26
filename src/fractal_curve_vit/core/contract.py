"""core.contract — 三级变量规范（T1 Schema / T2 集中派生与双阶段守卫）。

依赖边界（严格单向 L1）：
    仅依赖标准库、torch 与 ``fractal_curve_vit.core.constants``，
    不依赖任何 ``models/``、``utils/`` 或 ``training.py`` 模块。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from fractal_curve_vit.core.constants import (
    CAND_MAX_LEVEL_LIMIT,
    CAND_MIN_LEVEL_DEFAULT,
    DEFAULT_BASE_PATCH_SIZE,
    FPN_MAX_LEVELS,
    GELU_MLP_RATIO,
    HMFT_MIN_IMAGE_SIZE,
    K_COVERAGE_BASE,
    K_DEFAULT_CAP,
    K_MAX_HARD_LIMIT,
    K_MIN_HARD_LIMIT,
    MAX_LEVEL_CAPACITY,
    ROPE_PHYS_RATIO,
    SWIGLU_MLP_RATIO,
    TENSOR_CORE_ALIGNMENT,
    compute_max_level,
)

SplitterType = Literal["h1ss", "entmax", "uniform"]
RopeMode = Literal["dual", "axial_2d", "fractal", "none"]
PoolMode = Literal["cls", "mean", "weighted"]
FFNType = Literal["swiglu", "gelu"]

_VALID_SPLITTERS = frozenset({"h1ss", "entmax", "uniform"})
_VALID_ROPE_MODES = frozenset({"dual", "axial_2d", "fractal", "none"})
_VALID_POOL_MODES = frozenset({"cls", "mean", "weighted"})
_VALID_FFN_TYPES = frozenset({"swiglu", "gelu"})


def _align_up(value: int, multiple: int) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def validate_c4_divisibility(
    topo_dim: int,
    level_capacity: int,
    *,
    context: str = "topological field",
) -> int:
    """校验 C4 拓扑子空间整除约束并返回 ``dim_per_subspace``。

    要求：``level_capacity >= 1`` 且 ``topo_dim`` 是 ``2 * level_capacity`` 的正整数倍。
    """
    if level_capacity < 1:
        raise ValueError(f"{context}: level_capacity must be positive, got {level_capacity}")
    divisor = 2 * level_capacity
    if topo_dim < divisor or topo_dim % divisor != 0:
        raise ValueError(
            f"C4 violation in {context}: topo_dim={topo_dim} must be a positive multiple of "
            f"2 * level_capacity = {divisor}"
        )
    return topo_dim // level_capacity


@dataclass(frozen=True, slots=True)
class FractalViTConfig:
    """T1 外部输入唯一配置对象（最小正交模型规格 + 消融开关 + Gate 4 受控覆写）。"""

    dim: int
    heads: int
    dim_head: int
    num_classes: int
    channels: int = 3
    base_patch_size: int = DEFAULT_BASE_PATCH_SIZE
    conv_layers: int = 2
    depth: int = 12
    dropout: float = 0.0
    drop_path_rate: float = 0.0
    pool: PoolMode = "cls"
    ffn_type: FFNType = "swiglu"
    rope_mode: RopeMode = "dual"
    splitter_type: SplitterType = "h1ss"
    use_batch_norm: bool = True
    use_dynamic_weight: bool = False
    use_embed_rope: bool = False
    use_pattern_plugin: bool = False
    use_lca_bias: bool = False
    use_residual_gate: bool = True
    use_alpha_modulator: bool = True
    use_logit_clamp: bool = True
    use_final_norm: bool = True
    use_value_ste_gate: bool = True
    enable_nan_grad_hooks: bool = False
    enable_grad_firewall: bool = False
    # Gate 4 受控消融覆写（默认为 None；非 None 在 derive_static_spec 中校验 T3 硬边界）
    override_mlp_dim: int | None = None
    override_num_tokens_k: int | None = None
    override_cand_max_level: int | None = None
    override_uniform_grid_level: int | None = None

    def __post_init__(self) -> None:
        derive_static_spec(self)


@dataclass(frozen=True, slots=True)
class StaticModelSpec:
    """T2 构造期派生不变量（纯函数由 T1 + T3 导出，下游模块只读使用）。"""

    level_capacity: int
    phys_dim: int
    topo_dim: int
    dim_per_subspace: int
    embed_phys_dim: int
    mlp_dim: int
    fpn_levels: int
    cand_min_level: int
    cand_max_capacity: int
    uniform_grid_level: int | None
    num_candidates_cap: int
    static_k: int
    rope_grid_scale: float
    drop_path_rates: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class RuntimeDepthSpec:
    """T2 前向运行态派生量（零维 ``torch.long`` 张量）。"""

    l_img_t: torch.Tensor
    active_max_t: torch.Tensor


def derive_static_spec(config: FractalViTConfig) -> StaticModelSpec:
    """纯函数 ``T2_static = f_static(T1, T3)``，构造期唯一校验与派生源。"""
    level_cap = MAX_LEVEL_CAPACITY
    max_cand_allowed = min(level_cap, CAND_MAX_LEVEL_LIMIT)
    cand_min = CAND_MIN_LEVEL_DEFAULT

    if config.dim < 1 or config.heads < 1 or config.dim_head < 1 or config.num_classes < 1:
        raise ValueError(
            "dim, heads, dim_head, and num_classes must all be positive, got "
            f"dim={config.dim}, heads={config.heads}, "
            f"dim_head={config.dim_head}, num_classes={config.num_classes}"
        )
    if config.channels < 1:
        raise ValueError(f"channels must be positive, got {config.channels}")
    if config.conv_layers < 1:
        raise ValueError(f"conv_layers must be positive, got {config.conv_layers}")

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
    if config.rope_mode not in _VALID_ROPE_MODES:
        raise ValueError(
            f"rope_mode must be one of {sorted(_VALID_ROPE_MODES)}, got {config.rope_mode!r}"
        )
    if config.splitter_type not in _VALID_SPLITTERS:
        raise ValueError(
            f"splitter_type must be one of {sorted(_VALID_SPLITTERS)}, got {config.splitter_type!r}"
        )

    # 1. RoPE 维度拆分（dim_head 级）与 C4 校验
    if config.rope_mode == "none":
        phys_dim, topo_dim, dim_per_subspace = 0, 0, 0
    elif config.rope_mode == "axial_2d":
        phys_dim, topo_dim, dim_per_subspace = config.dim_head, 0, 0
        if phys_dim < 4 or phys_dim % 4 != 0:
            raise ValueError(
                f"axial_2d requires dim_head to be a positive multiple of 4, got {config.dim_head}"
            )
    elif config.rope_mode == "fractal":
        phys_dim = int(round(config.dim_head * ROPE_PHYS_RATIO))
        topo_dim = config.dim_head - phys_dim
        dim_per_subspace = validate_c4_divisibility(
            topo_dim, level_cap, context="ManifoldNativeAttention.fractal"
        )
    else:  # dual
        phys_dim = int(round(config.dim_head * ROPE_PHYS_RATIO))
        topo_dim = config.dim_head - phys_dim
        if phys_dim < 4 or phys_dim % 4 != 0:
            raise ValueError(
                "dual rope requires physical field dim to be a positive multiple of 4, "
                f"got {phys_dim}"
            )
        dim_per_subspace = validate_c4_divisibility(
            topo_dim, level_cap, context="ManifoldNativeAttention.dual"
        )

    # embedding 级物理场切分（供 PatchEmbed 使用，与 per-head phys_dim 区分）
    embed_phys_dim = int(round(config.dim * ROPE_PHYS_RATIO))
    if config.use_embed_rope:
        validate_c4_divisibility(
            config.dim - embed_phys_dim, level_cap, context="PatchEmbed.rope_fractal"
        )

    # 2. Gate 4: override_mlp_dim 派生与校验（禁止静默向上对齐）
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

    # 3. splitter_type × override_* 3×4 互斥与 T3 硬边界校验
    if config.splitter_type == "uniform":
        if config.override_num_tokens_k is not None:
            raise ValueError(
                "override_num_tokens_k is forbidden when splitter_type='uniform'"
            )
        if config.override_cand_max_level is not None:
            raise ValueError(
                "override_cand_max_level is forbidden when splitter_type='uniform'"
            )
        grid_lv = (
            max_cand_allowed
            if config.override_uniform_grid_level is None
            else config.override_uniform_grid_level
        )
        if not (1 <= grid_lv <= max_cand_allowed):
            raise ValueError(
                f"override_uniform_grid_level={grid_lv} must be in [1, {max_cand_allowed}]"
            )
        uniform_grid_level: int | None = grid_lv
        cand_max_capacity = grid_lv
        num_candidates_cap = 1 << (2 * grid_lv)
        static_k = num_candidates_cap
    else:
        if config.override_uniform_grid_level is not None:
            raise ValueError(
                "override_uniform_grid_level is only valid when splitter_type='uniform'"
            )
        uniform_grid_level = None
        cand_max_capacity = (
            max_cand_allowed
            if config.override_cand_max_level is None
            else config.override_cand_max_level
        )
        if not (cand_min <= cand_max_capacity <= max_cand_allowed):
            raise ValueError(
                f"override_cand_max_level={cand_max_capacity} must be in "
                f"[{cand_min}, {max_cand_allowed}]"
            )
        num_candidates_cap = sum(
            1 << (2 * lv) for lv in range(cand_min, cand_max_capacity + 1)
        )
        if config.override_num_tokens_k is None:
            raw_k = int(num_candidates_cap * K_COVERAGE_BASE)
            static_k = max(
                min(K_MIN_HARD_LIMIT, num_candidates_cap),
                min(K_DEFAULT_CAP, raw_k),
            )
        else:
            k_min = min(K_MIN_HARD_LIMIT, num_candidates_cap)
            k_max = min(K_MAX_HARD_LIMIT, num_candidates_cap)
            if not (k_min <= config.override_num_tokens_k <= k_max):
                raise ValueError(
                    f"override_num_tokens_k={config.override_num_tokens_k} must be in "
                    f"[{k_min}, {k_max}]"
                )
            static_k = config.override_num_tokens_k

    # 4. DropPath 线性递增序列
    if config.depth == 0:
        drop_path_rates: tuple[float, ...] = ()
    elif config.depth == 1:
        drop_path_rates = (0.0,)
    else:
        drop_path_rates = tuple(
            config.drop_path_rate * i / (config.depth - 1) for i in range(config.depth)
        )

    if config.splitter_type == "uniform":
        fpn_levels = 1
    else:
        fpn_levels = min(
            config.conv_layers,
            FPN_MAX_LEVELS,
            cand_max_capacity - cand_min + 1,
        )

    return StaticModelSpec(
        level_capacity=level_cap,
        phys_dim=phys_dim,
        topo_dim=topo_dim,
        dim_per_subspace=dim_per_subspace,
        embed_phys_dim=embed_phys_dim,
        mlp_dim=mlp_dim,
        fpn_levels=fpn_levels,
        cand_min_level=cand_min,
        cand_max_capacity=cand_max_capacity,
        uniform_grid_level=uniform_grid_level,
        num_candidates_cap=num_candidates_cap,
        static_k=static_k,
        rope_grid_scale=float(1 << level_cap),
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
    l_img_val = min(
        static_spec.level_capacity,
        compute_max_level(
            (height, width),
            base_patch_size,
            max_level_limit=static_spec.level_capacity,
        ),
    )
    l_img_t = torch.tensor(l_img_val, dtype=torch.long, device=device)
    upper = (
        static_spec.uniform_grid_level
        if static_spec.uniform_grid_level is not None
        else static_spec.cand_max_capacity
    )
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
    conv_layers: int = 2,
    depth: int = 12,
    use_batch_norm: bool = True,
    override_uniform_grid_level: int | None = None,
    override_mlp_dim: int | None = None,
    rope_mode: RopeMode = "none",
    ffn_type: FFNType = "gelu",
    drop_path_rate: float = 0.0,
    dropout: float = 0.0,
) -> FractalViTConfig:
    """标准 2 幂均匀网格 ViT 基线预设（关闭全部创新开关）。"""
    return FractalViTConfig(
        dim=dim,
        heads=heads,
        dim_head=dim_head,
        num_classes=num_classes,
        channels=channels,
        base_patch_size=base_patch_size,
        conv_layers=conv_layers,
        depth=depth,
        pool="cls",
        dropout=dropout,
        drop_path_rate=drop_path_rate,
        ffn_type=ffn_type,
        rope_mode=rope_mode,
        splitter_type="uniform",
        use_batch_norm=use_batch_norm,
        use_pattern_plugin=False,
        use_lca_bias=False,
        use_residual_gate=False,
        use_alpha_modulator=False,
        use_logit_clamp=False,
        use_final_norm=True,
        use_value_ste_gate=False,
        enable_nan_grad_hooks=False,
        override_mlp_dim=override_mlp_dim,
        override_uniform_grid_level=override_uniform_grid_level,
    )


def fractal_vit_config(
    dim: int,
    heads: int,
    dim_head: int,
    num_classes: int,
    *,
    channels: int = 3,
    base_patch_size: int = DEFAULT_BASE_PATCH_SIZE,
    conv_layers: int = 2,
    depth: int = 12,
    use_batch_norm: bool = True,
    use_dynamic_weight: bool = False,
    use_embed_rope: bool = False,
    override_mlp_dim: int | None = None,
    override_cand_max_level: int | None = None,
    override_num_tokens_k: int | None = None,
    splitter_type: SplitterType = "h1ss",
    rope_mode: RopeMode = "dual",
    pool: PoolMode = "cls",
    ffn_type: FFNType = "swiglu",
    drop_path_rate: float = 0.0,
    dropout: float = 0.0,
    use_pattern_plugin: bool = False,
    use_lca_bias: bool = False,
    use_value_ste_gate: bool = True,
    enable_nan_grad_hooks: bool = False,
    enable_grad_firewall: bool = False,
) -> FractalViTConfig:
    """完整 ``FractalCurveViT`` 实验预设。"""
    return FractalViTConfig(
        dim=dim,
        heads=heads,
        dim_head=dim_head,
        num_classes=num_classes,
        channels=channels,
        base_patch_size=base_patch_size,
        conv_layers=conv_layers,
        depth=depth,
        pool=pool,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
        ffn_type=ffn_type,
        rope_mode=rope_mode,
        splitter_type=splitter_type,
        use_batch_norm=use_batch_norm,
        use_dynamic_weight=use_dynamic_weight,
        use_embed_rope=use_embed_rope,
        use_pattern_plugin=use_pattern_plugin,
        use_lca_bias=use_lca_bias,
        use_residual_gate=True,
        use_alpha_modulator=True,
        use_logit_clamp=True,
        use_final_norm=True,
        use_value_ste_gate=use_value_ste_gate,
        enable_nan_grad_hooks=enable_nan_grad_hooks,
        enable_grad_firewall=enable_grad_firewall,
        override_mlp_dim=override_mlp_dim,
        override_num_tokens_k=override_num_tokens_k,
        override_cand_max_level=override_cand_max_level,
    )


__all__ = [
    "FFNType",
    "FractalViTConfig",
    "PoolMode",
    "RopeMode",
    "RuntimeDepthSpec",
    "SplitterType",
    "StaticModelSpec",
    "derive_runtime_depth",
    "derive_static_spec",
    "fractal_vit_config",
    "validate_c4_divisibility",
    "vit_baseline_config",
]
