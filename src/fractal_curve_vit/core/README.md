# core

## Overview
L1 Foundation layer for `fractal_curve_vit`. Provides single-source-of-truth T3 constants (`constants.py`), the T1/T2 three-tier variable contract and dual-stage derivation guards (`contract.py`), static Hilbert topology lookup tables, power-of-two Hilbert curve bijections, fractal level metadata and base-4 prefix indexing, the R12 auxiliary loss (`L_tree` + `L_skew`), and bounded softplus with diagnostic counters. Depends on no upper layers (`models/`, `utils/`, `training.py`).

## Interface
- `[constants.py:EMBEDDING_INIT_STD]`, `[constants.py:HILBERT_BIAS_SCALE]`, `[constants.py:LEVEL_BIAS_SCALE]`, `[constants.py:SPLITTER_TEMP_START]`, `[constants.py:SPLITTER_TEMP_END]`, `[constants.py:SPLITTER_TEMP_SCHEDULE]`
- `[constants.py:MAX_LEVEL_CAPACITY]`, `[constants.py:CAND_MIN_LEVEL_DEFAULT]`, `[constants.py:CAND_MAX_LEVEL_LIMIT]`, `[constants.py:DEFAULT_BASE_PATCH_SIZE]`, `[constants.py:FPN_MAX_LEVELS]`, `[constants.py:ROPE_PHYS_RATIO]`, `[constants.py:ROPE_MACRO_RATIO]`, `[constants.py:ROPE_MACRO_BASE]`, `[constants.py:ROPE_BASE]`, `[constants.py:ROPE_DELTA_THETA_INIT]`, `[constants.py:ATTENTION_MASK_FILL]`, `[constants.py:SWIGLU_MLP_RATIO]`, `[constants.py:GELU_MLP_RATIO]`, `[constants.py:TENSOR_CORE_ALIGNMENT]`
- `[constants.py:EPS]`, `[constants.py:GUMBEL_EPSILON]`, `[constants.py:LOG_EPSILON]`, `[constants.py:DIVISION_EPSILON]`, `[constants.py:PROB_EPSILON]`, `[constants.py:SHAPE_NORM_EPSILON]`, `[constants.py:ENTMAX_DENOM_EPS]`, `[constants.py:DEAD_GRAD_NORM]`, `[constants.py:DEPTH0_THRESHOLD]`
- `[constants.py:TEMPERATURE_MIN]`, `[constants.py:LOGIT_CLAMP_BOUND]`, `[constants.py:GRAD_CLAMP_BOUND]`, `[constants.py:SCALE_CLAMP_BOUND]`
- `[constants.py:GRAD_SCALER_INIT_SCALE]`, `[constants.py:GRAD_SCALER_GROWTH_INTERVAL]`, `[constants.py:GRAD_SCALER_BACKOFF_FACTOR]`, `[constants.py:GRAD_CLIP_BASE_LR]`, `[constants.py:GRAD_CLIP_BASE_NORM]`, `[constants.py:GRAD_CLIP_MIN_NORM]`, `[constants.py:GRAD_CLIP_MAX_NORM]`
- `[constants.py:K_COVERAGE_BASE]`, `[constants.py:K_COVERAGE_MIN]`, `[constants.py:K_COVERAGE_MAX_HARD]`, `[constants.py:K_ADAPTIVE_REFERENCE_SIZE]`, `[constants.py:K_MIN_HARD_LIMIT]`, `[constants.py:K_DEFAULT_CAP]`, `[constants.py:K_MAX_HARD_LIMIT]`, `[constants.py:SHAPE_LOW_FREQ_BUCKETS]`, `[constants.py:SHAPE_HIGH_FREQ_BUCKETS]`
- `[constants.py:HMFT_BLOCK_SIZES]`, `[constants.py:HMFT_K_HARD_GLOBAL_POOL]`, `[constants.py:HMFT_K_SOFT_BUDGET]`, `[constants.py:HMFT_MIN_IMAGE_SIZE]`, `[constants.py:MAMBA_LITE_PARAMS_TARGET]`
- `[constants.py:POLAR_VORONOI_SIGMA_FINAL]`, `[constants.py:POLAR_VORONOI_EPOCH_SOFT_START]`, `[constants.py:POLAR_VORONOI_EPOCH_FULL]`, `[constants.py:POLAR_VORONOI_WBA64_BOUNDARY]`, `[constants.py:EAHBP_BLOCK_SIZE]`, `[constants.py:R12_LAMBDA_TREE]`, `[constants.py:R12_LAMBDA_SKEW]`, `[constants.py:LEARNABLE_QUOTA_ENABLED]`, `[constants.py:QUOTA_ENTROPY_WEIGHT]`
- `[constants.py:NEXT_DIR_TABLE]`, `[constants.py:GEOM_MAP_TABLE]`, `[constants.py:HilbertTopologyLUT]` (`__init__()`, `extra_repr()`)
- `[constants.py:quadtree_node_count]`, `[constants.py:compute_max_level]`, `[constants.py:compute_k_bounds]`, `[constants.py:clamp_temperature]`, `[constants.py:splitter_temperature]`, `[constants.py:dynamic_grad_clip_norm]`
- `[contract.py:SplitterType]`, `[contract.py:RopeMode]`, `[contract.py:PoolMode]`, `[contract.py:FFNType]`, `[contract.py:validate_c4_divisibility]`, `[contract.py:FractalViTConfig]` (frozen dataclass with Gate 4 `override_*` fields), `[contract.py:StaticModelSpec]`, `[contract.py:RuntimeDepthSpec]` (`l_img_t`, `active_max_t`), `[contract.py:derive_static_spec]`, `[contract.py:derive_runtime_depth]`, `[contract.py:vit_baseline_config]`, `[contract.py:fractal_vit_config]`
- `[curve_hilbert.py:HilbertCurve]` (`xy_to_d_batch`, `d_to_xy_batch`, `xy_to_d`, `d_to_xy`), `[curve_hilbert.py:xy_to_hilbert_distance]`, `[curve_hilbert.py:hilbert_distance_to_xy]`
- `[levels_info.py:LevelsInfo]` (`data`, `max_level`, `paths`, `depths`, `get_hilbert_indices`), `[levels_info.py:hilbert_index]`, `[levels_info.py:normalize_hilbert_index]`, `[levels_info.py:recover_levels_data]`
- `[measure_auxiliary_loss.py:R12AuxLoss]` (`compute_l_tree`, `compute_l_skew`, `forward`, read-only properties `alpha_tree`, `alpha_skew`), `[measure_auxiliary_loss.py:balanced_prior]`, `[measure_auxiliary_loss.py:batch_depth_distribution]`, `[measure_auxiliary_loss.py:soft_depth_distribution]` (supports `active_cand_mask`)
- `[numerical_stability.py:SafeSoftplus]` (`__init__(threshold=SCALE_CLAMP_BOUND)`, `forward`), `[numerical_stability.py:increment_nan_fix]`, `[numerical_stability.py:get_nan_fix_count]`, `[numerical_stability.py:reset_nan_fix_count]`

## Invariants
- `[__init__.py]` L1 Foundation layer does not import `models/`, `utils/`, or `training.py`.
- `[constants.py]` All public constants are annotated with `typing.Final[...]` as the T3 single source of truth; `[constants.py:GUMBEL_EPSILON/LOG_EPSILON/DIVISION_EPSILON/PROB_EPSILON/SHAPE_NORM_EPSILON]` all equal `EPS` (`1e-6`); `[constants.py:SPLITTER_TEMP_END]` equals `TEMPERATURE_MIN` (`0.3`).
- `[constants.py:HilbertTopologyLUT.__init__]` registers `next_dir_table` and `geom_map_table` with `persistent=False` so they are excluded from `state_dict`.
- `[constants.py:compute_max_level]` raises `ValueError` if `min_patch_size <= 0`, returns `0` if `side < min_patch_size`, and clamps output to `[0, max_level_limit]` (default `MAX_LEVEL_CAPACITY = 6`).
- `[contract.py:FractalViTConfig.__post_init__]` invokes `derive_static_spec(self)` to validate `base_patch_size`, C4 divisibility, `ffn_type`/`rope_mode`/`splitter_type`, SwiGLU alignment, and Gate 4 `override_*` bounds; `derive_static_spec` caps default `static_k` at `K_DEFAULT_CAP` (`min(K_DEFAULT_CAP, int(num_candidates_cap * K_COVERAGE_BASE))`) and sets `fpn_levels = 1` for `splitter_type == "uniform"` (otherwise `min(conv_layers, FPN_MAX_LEVELS, cand_max_capacity - cand_min + 1)`). `[contract.py:derive_runtime_depth]` guards `min(height, width) < HMFT_MIN_IMAGE_SIZE` and returns 0-D `torch.long` tensors (`l_img_t`, `active_max_t`).
- `[constants.py:compute_k_bounds]` enforces `K_min >= K_MIN_HARD_LIMIT` (`8`) and `K_max <= K_MAX_HARD_LIMIT` (`8192`) (also `K_max >= K_MIN_HARD_LIMIT` when `token_coverage_max is None`).
- `[constants.py:clamp_temperature]` and `[constants.py:splitter_temperature]` clamp output to `min=TEMPERATURE_MIN` (`0.3`); `splitter_temperature` clamps `progress` to `[0.0, 1.0]`.
- `[constants.py:dynamic_grad_clip_norm]` clamps output to `[GRAD_CLIP_MIN_NORM, GRAD_CLIP_MAX_NORM]` (`[0.5, 2.0]`).
- `[curve_hilbert.py:_require_power_of_two]` raises `ValueError` unless `n > 0 and (n & (n - 1)) == 0`; `[curve_hilbert.py:HilbertCurve.xy_to_d_batch]` raises `ValueError` if `x.shape != y.shape`.
- `[levels_info.py:recover_levels_data]` accepts 3D as-is, 2D only when `data.shape[1] % (max_level + 1) == 0`, and 4D only when `shape[1] == 1 and shape[2] == 1`; otherwise raises `ValueError`.
- `[levels_info.py:LevelsInfo.paths]` clamps path entries to `[0, 3]`; `[levels_info.py:hilbert_index]` returns `0` for `depth <= 0` or empty path dimension and clamps gather index `(depth - 1)` to `[0, encoded.shape[-1] - 1]`.
- `[levels_info.py:normalize_hilbert_index]` clamps `depth_safe` to `[1, 12]` and `four_pow` to `max=1e9`, returning `0` where `depth <= 0`.
- `[measure_auxiliary_loss.py:batch_depth_distribution]` excludes padding (`depths < 0`), clamps bin index to `[0, max_level]`, and clamps the denominator with `min=EPS`.
- `[measure_auxiliary_loss.py:R12AuxLoss.compute_l_tree]` penalizes only `child_logits > parent_logits` via `torch.relu(child_logits - parent_logits).pow(2).mean()` (returning `0.0` for empty edges when `edge_mask is None`); `[measure_auxiliary_loss.py:R12AuxLoss.compute_l_skew]` clamps `p` and `q` inside `log` with `min=EPS` and maps `p <= 0` terms to `0`.
- `[numerical_stability.py:SafeSoftplus.forward]` clamps both input and output to `max=self.threshold` (default `SCALE_CLAMP_BOUND = 15.0`).
- `[numerical_stability.py:get_nan_fix_count]` returns a shallow copy `dict(_nan_fix_counter)` so caller mutations do not affect internal state.

## Side Effects
- `[constants.py:NEXT_DIR_TABLE/GEOM_MAP_TABLE]` allocates two module-level `torch.long` tensors at import time.
- `[constants.py:HilbertTopologyLUT.__init__]` clones `NEXT_DIR_TABLE` and `GEOM_MAP_TABLE` and registers them as non-persistent `nn.Module` buffers.
- `[levels_info.py:LevelsInfo.__post_init__]` reassigns `self.data` via `recover_levels_data(self.data, self.max_level)`.
- `[measure_auxiliary_loss.py:R12AuxLoss.__init__]` registers fixed non-negative buffers `_lambda_tree` and `_lambda_skew` initialized from `R12_LAMBDA_TREE` and `R12_LAMBDA_SKEW` (exposed via read-only properties `alpha_tree` and `alpha_skew`).
- `[numerical_stability.py:_nan_fix_counter]` maintains a module-level mutable dict mutated by `increment_nan_fix` and cleared/reset by `reset_nan_fix_count`.

## Verification
- Run: `uv run pytest` (or `.venv/bin/pytest` if `uv` is not on `PATH`)
