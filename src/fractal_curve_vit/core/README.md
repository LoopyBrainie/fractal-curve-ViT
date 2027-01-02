# core

## Overview
L1 Foundation layer for `fractal_curve_vit`. Provides single-source-of-truth T3 constants (`constants.py`), the T1/T2 three-tier variable contract and dual-stage derivation guards (`contract.py`), static 8-state D4 Hilbert lookup tables, power-of-two Hilbert curve bijections, fractal level metadata, and bounded softplus with diagnostic counters. Depends on no upper layers (`models/`, `utils/`, `training.py`).

## Interface
- `[constants.py]` T3 `Final[...]` constants:
  - Architecture & RoPE: `EMBEDDING_INIT_STD`, `CAND_MIN_LEVEL_DEFAULT` (`1`), `CAND_MAX_LEVEL_LIMIT` (`4`), `CAND_MAX_LEVEL_OVERRIDE_LIMIT` (`5`), `DEFAULT_BASE_PATCH_SIZE` (`4`), `ROPE_CARTESIAN_THETA` (`100.0`), `ROPE_DEFAULT_GRID_SCALE` (`16.0`), `ROPE_MACRO_RATIO` (`0.5`), `ROPE_MACRO_BASE` (`1000.0`), `ROPE_BASE` (`10000.0`), `ATTENTION_MASK_FILL` (`-1e4`), `ATTN_TAU_MAX` (`12.5`), `TREE_BIAS_ALPHA_INIT` (`-4.0`), `SWIGLU_MLP_RATIO` (`8/3`), `GELU_MLP_RATIO` (`4.0`), `TENSOR_CORE_ALIGNMENT` (`64`).
  - Stage 1/2/6/7: `DIVISIVE_RMS_TAU_INIT` (`0.25`), `ANOVA_SNR_SCALE` (`0.01`), `SCORER_RANK_BUDGET` (`8192`), `D4_SMOOTHER_KERNEL_PARAMS` (`2`), `D4_SMOOTHER_LOGIT_INIT` (`-4.0`), `TREE_DP_TAU` (`0.25`), `TREE_ENVELOPE_TAU` (`0.10`), `SPLITTER_TEMP_START` (`1.0`), `SPLITTER_TEMP_END` (`0.3`), `SPLITTER_NOISE_START` (`1.0`), `SPLITTER_NOISE_END` (`0.0`), `MEASURE_HOMOTOPY_END` (`0.30`), `EMA_WARMUP_NUMERATOR` (`1.0`), `EMA_WARMUP_DENOMINATOR` (`10.0`), `DEFAULT_WEIGHT_DECAY` (`0.05`), `DEFAULT_MAX_GRAD_NORM` (`1.0`), `DEFAULT_MIN_LR_RATIO` (`0.01`).
  - Numerical & bounds: `EPS` (`1e-6`), `LOG_EPSILON`, `DIVISION_EPSILON`, `PROB_EPSILON`, `DEAD_GRAD_NORM` (`1e-8`), `TEMPERATURE_MIN` (`0.3`), `GRAD_CLAMP_BOUND` (`20.0`), `SCALE_CLAMP_BOUND` (`15.0`), `GRAD_SCALER_INIT_SCALE` (`2048.0`), `GRAD_SCALER_GROWTH_INTERVAL` (`500`), `GRAD_SCALER_BACKOFF_FACTOR` (`0.5`), `K_COVERAGE_*`, `K_MIN_HARD_LIMIT` (`4`), `K_DEFAULT_CAP` (`64`), `K_MAX_HARD_LIMIT` (`8192`), `HMFT_MIN_IMAGE_SIZE` (`32`), `HMFT_K_HARD_GLOBAL_POOL` (`8`).
  - Static LUT & pure helpers: `D4_GEOM_TABLE`, `D4_NEXT_TABLE`, `HilbertTopologyLUT`, `quadtree_node_count`, `compute_max_level`, `compute_k_bounds`, `clamp_temperature`.
- `[contract.py]` T1/T2 schema & pure derivation: `SplitterType` (`"h1ss" | "uniform"`), `PoolMode` (`"cls" | "measure"`), `FFNType` (`"swiglu" | "gelu"`), `FrameFiLMMode` (`"off" | "depth_only" | "fractal_frame"`), `validate_c4_divisibility`, `FractalViTConfig` (frozen dataclass with 5 Gate 4 `override_*` fields including `override_rope_grid_scale`, and `use_attn_measure_bias: bool | None = None`), `StaticModelSpec` (including derived `rope_grid_scale` and `use_attn_measure_bias: bool`), `RuntimeDepthSpec` (`l_img_t`, `active_max_t`), `TrainConfig`, `TrainStepSchedule` (`canonical_eval()`), `derive_static_spec`, `derive_runtime_depth`, `derive_step_schedule`, `vit_baseline_config`, `fractal_vit_config`.
- `[curve_hilbert.py]` `HilbertCurve` (`xy_to_d_batch`, `d_to_xy_batch`, `xy_to_d`, `d_to_xy`), `xy_to_hilbert_distance`, `hilbert_distance_to_xy`.
- `[numerical_stability.py]` `SafeSoftplus`, `increment_nan_fix`, `get_nan_fix_count`, `reset_nan_fix_count`.

## Invariants
- L1 Foundation layer does not import `models/`, `utils/`, or `training.py`.
- All public constants in `constants.py` are `typing.Final[...]` and listed in `__all__`; downstream modules may not redefine or re-export uppercase T3 constants (`tests/math_invariance/test_variable_contract_gates.py`).
- `[contract.py:derive_static_spec]` decouples `rope_grid_scale` from `cand_max_capacity` (defaults to `ROPE_DEFAULT_GRID_SCALE = 16.0` for both `uniform` and `h1ss`, and across `L=4/5`; `override_rope_grid_scale` must be finite and `> 0.0`).
- `[contract.py:derive_static_spec]` auto-derives `use_attn_measure_bias = (config.pool == "measure")` when `None`, while preserving explicit `bool` overrides.
- `[contract.py:derive_static_spec]` enforces `(static_k - 4) % 3 == 0`, C4 divisibility (`topo_dim` a positive multiple of `2 * l_active`), and SwiGLU `TENSOR_CORE_ALIGNMENT` (`64`).
- `[constants.py:HilbertTopologyLUT.__init__]` registers `d4_next_table` and `d4_geom_table` with `persistent=False`.

## Side Effects
- `[constants.py:D4_GEOM_TABLE/D4_NEXT_TABLE]` allocate two static `torch.long` tensors at import time.
- `[numerical_stability.py:_nan_fix_counter]` maintains a module-level mutable counter dict.

## Verification
- Run: `uv run pytest` (or `.venv/bin/pytest` if `uv` is not on `PATH`)
