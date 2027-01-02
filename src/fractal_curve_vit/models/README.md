# models

## Overview
L2/L3/L4 neural architecture layer for `fractal_curve_vit`. Implements exact centered Riemann-pyramid ANOVA (`quadtree_candidates.py`), dyadic overlapping `DWStem` + `FractalFrameFiLM` (`patch_embed.py`), constructive prefix-closed quadtree splitting with `D4SymmetricSmoother2D`, difference-`softplus` Soft-Min envelope, sub-ULP fixed-point `_SafeguardedNewtonBisectionIFT`, and frontier-decoupled norm-preserving spherical `STE-2c` (`hilbert_splitter.py`), centered `Cartesian2DRoPE` & 8-state D4 `DirectionAwareSubspacedRoPE` (`fractal_rope.py`), `FractalGeometry` & `tree_geodesic_distance` (`fractal_path.py`), `ManifoldNativeAttention` with homotopy measure bias (`manifold_attention.py`), `AdaptiveFractalFeedForward` (`swiglu.py`), `FractalTransformerBlock` with `probe_child_weights` (`transformer_block.py`), and `FractalCurveViT` / `RadonNikodymMeasurePool` (`fractal_vit.py`).

## Interface
- `[quadtree_candidates.py]` `QuadtreeCandidateGrid` (static `persistent=False` buffers including `std_quads [N_cand, max_capacity]`), `build_riemann_projection_1d`, `extract_riemann_pyramid_and_anova` (centered `feat_c` for `s_top`/`v_tot`/`var_bet`/`var_wit`, uncentered `mu_top` for `node_feats`, 1-channel `feat_c_sq` `einsum` for `feat_h != top_side`), `RegionScorer` (low-rank spherical MLP + ANOVA MLP + local rate-distortion prior `r_hat = log1p(expm1(g_bet) * 4^{-d_u})` + `depth_bias`; supports `:n_int`), `UniformGridGenerator`.
- `[patch_embed.py]` `DivisiveRMS2d`, `DWStem` (zero BN/GN), `FractalFrameFiLM` (`off | depth_only | fractal_frame`), `HilbertNativePatchEmbed` (`forward` preserving 3-tuple and `forward_with_internal_pre_film` returning Pre-FiLM `.detach()` `:n_int` features).
- `[hilbert_splitter.py]` `SplitDecision`, `D4SymmetricSmoother2D` (2 params `theta` init `-4.0`, `a_k = sigmoid(theta_k) / 16`, `w_0 = 1 - 4a_1 - 4a_2`, `replicate` padding), `_tree_log_mean_exp_backup`, `_soft_min_prefix_envelope` (difference-`softplus` recurrence in FP32), `_SafeguardedNewtonBisectionIFT` (strict `< 0` upper bracket + IEEE-754 sub-ULP fixed-point stall detection), `HilbertOptimalSplitter`, `_spherical_agg` (symmetric-`+EPS` norm-preserving spherical aggregation), `attach_ste2c_counterfactual` (`[B, K]` frontier-decoupled gather with `pa >= 0` sentinel masking and optional `scale_by_leaf_count`).
- `[fractal_rope.py]` `Cartesian2DRoPE` (centered `(coords - 0.5) * grid_scale`), `DirectionAwareSubspacedRoPE` (accepts precomputed `std_quads`, exposes `apply_precomputed` for Q/K sharing).
- `[fractal_path.py]` `FractalGeometry` (immutable geometry bundle with optional `std_quads`; `gather`, `with_depths`, `slice_children`, `prepend_cls`, `to_device`, `cls_sentinel`), `common_ancestor_depth`, `tree_geodesic_distance`.
- `[manifold_attention.py]` `attention_mask_from_depths`, `_rms_norm_param_free`, `ManifoldNativeAttention` (`_head_tau`, `_prepare_qk(..., query_only=..., key_only=...)`, Q/K shared `(cos_t, sin_t)`, homotopy `delta_mu_h` giving `mu_eff = beta * (1 + delta_mu_h)`).
- `[swiglu.py]` `SwiGLUFFN`, `AdaptiveFractalFeedForward`.
- `[transformer_block.py]` `DropPath`, `FractalTransformerBlock` (`forward(..., measure_beta=...)`, `@torch.no_grad()` `probe_child_weights` using `_prepare_qk(..., key_only=True)`).
- `[fractal_vit.py]` `TrainingStats`, `RadonNikodymMeasurePool` (parameter-free RMSNorm on score branch before `w1`), `FractalCurveViT` (`apply_step_schedule`, `forward`).

## Invariants
- Depends only on `core/` and peer modules inside `models/`.
- Zero `@torch._dynamo.disable`, zero `lru_cache`, zero hot-path `.item()`/`.tolist()`, `graph_break_count == 0`.
- FP32 islands preserved for Riemann pyramid/ANOVA, `RegionScorer`, `D4SymmetricSmoother2D`/`LogMeanExp`/Soft-Min/Newton-IFT, `SphericalAgg`/`STE-2c`, dual RoPE rotations, `RadonNikodymMeasurePool` score branch, and final classification head.
- Centered ANOVA guarantees shift invariance of `polar_stats[..., 1:]` (`g_bet`, `g_wit`) under large DC offsets without float32 catastrophic cancellation while keeping `x_all` features uncentered.
- Difference-`softplus` `_soft_min_prefix_envelope` + breadth-first `:n_int` indexing + `argsort(..., descending=True, stable=True)` guarantees zero prefix-closure violations in `float32`.
- `attach_ste2c_counterfactual` strictly masks `pa >= 0` and clamps `pa.clamp(min=0)` before gather, and applies `leaf_count_int` division only when `pool == "cls" and not static_spec.use_attn_measure_bias`.

## Side Effects
- `[hilbert_splitter.py:HilbertOptimalSplitter]` updates persistent 0-D buffers `newton_tau` and `noise_scale` in-place via `set_schedule`; advances RNG only when `self.training` is True.
- `[fractal_vit.py:FractalCurveViT]` updates persistent `measure_beta` buffer in-place via `apply_step_schedule` when `pool == "measure"`; registers backward `nan_to_num` hooks only when `enable_nan_grad_hooks=True` (default `False`).

## Verification
- Run: `uv run pytest` (or `.venv/bin/pytest` if `uv` is not on `PATH`)
