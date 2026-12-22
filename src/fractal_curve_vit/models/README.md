# models

## Overview
L2/L3/L4 neural architecture layer for `fractal_curve_vit`. Implements quadtree path encoding and depth-aware LCA bias, dual Cartesian/Direction-Aware Subspaced RoPE, manifold-native SDPA attention, H1SS (`HilbertOptimalSplitter`) and ablation-only H-Entmax (`HilbertOrderedEntmaxSplitter`) splitters, `HilbertPatternEncoder`, `HilbertNativePatchEmbed` (SharedConv + FPN + ROI-Align/interpolated pooling + DAFM), `SwiGLUFFN` / `AdaptiveFractalFeedForward`, `FractalTransformerBlock`, `AlphaModulator`, and the top-level `FractalCurveViT` classifier. Depends only on `core/` and peer modules inside `models/`.

## Interface
- `[alpha_modulator.py:AlphaModulator]` (`__init__(logit_scale=1.0, eps=EPS)`, `alpha_bounded()`, `forward(H, H_max)`, parameter `alpha_raw`)
- `[fractal_path.py:quadrant_paths]`, `[fractal_path.py:quadrant_paths_from_regions]`, `[fractal_path.py:hilbert_order_from_boxes]`, `[fractal_path.py:coords_from_paths]`, `[fractal_path.py:rotation_states]`, `[fractal_path.py:rotation_directions]`, `[fractal_path.py:common_ancestor_depth]`, `[fractal_path.py:lca_attention_bias]`
- `[fractal_path.py:VectorizedPathEncoder]` (`compute_quadrant_paths`, `compute_paths_from_regions`, `compute_common_ancestor_depth`), `[fractal_path.py:OrientationExtractor]` (`forward`, `orientation_mask`)
- `[fractal_rope.py:DirectionAwareSubspacedRoPE]` (`__init__`, `forward`, `enable_diagnostics`, property `embed_output`, `forward_no_rotate`), `[fractal_rope.py:Cartesian2DRoPE]` (`__init__`, `forward`, `apply_rotation`)
- `[hilbert_entmax.py:entmax_1_5]`, `[hilbert_entmax.py:HilbertLocalComplexity]`, `[hilbert_entmax.py:HilbertOrderedEntmaxSplitter]` (ablation-only alternative to H1SS; buffer `nonfinite_grad_count`)
- `[hilbert_splitter.py:gumbel_ste]`, `[hilbert_splitter.py:HilbertScoreSmoother]`, `[hilbert_splitter.py:HilbertOptimalSplitter]` (`select_topk_ste`, `forward`, `set_temperature`, `k = HMFT_K_HARD_GLOBAL_POOL`, parameter `logit_scale`), `[hilbert_splitter.py:selected_indices]`, `[hilbert_splitter.py:split_results_from_mask]`
- `[pattern_encoder.py:HilbertPatternEncoder]` (`__init__(dim, window_sizes=(3, 7, 15), out_dim=None, dropout=0.0)`, `forward`, parameter `scale`)
- `[manifold_attention.py:ATTENTION_MASK_FILL]`, `[manifold_attention.py:attention_mask_from_depths]`, `[manifold_attention.py:apply_attention_mask]`, `[manifold_attention.py:ManifoldNativeAttention]`
- `[patch_embed.py:build_fpn_pyramid]`, `[patch_embed.py:sampling_ratio]`, `[patch_embed.py:fpn_level]`, `[patch_embed.py:PatchEmbedOutput]`, `[patch_embed.py:HilbertNativePatchEmbed]` (`forward`, `forward_tensors`)
- `[swiglu.py:FFNType]`, `[swiglu.py:MLP_RATIO]`, `[swiglu.py:TENSOR_CORE_ALIGNMENT]`, `[swiglu.py:align_hidden_dim]`, `[swiglu.py:tensor_core_mlp_dim]`, `[swiglu.py:SwiGLUFFN]`, `[swiglu.py:AdaptiveFractalFeedForward]`
- `[transformer_block.py:FractalTransformerBlock]` (`__init__`, `forward`)
- `[fractal_vit.py:TrainingStats]`, `[fractal_vit.py:LogitsClamp]`, `[fractal_vit.py:pool_tokens]`, `[fractal_vit.py:FractalCurveViT]` (`forward`, `forward_image`, `forward_scored`)

## Invariants
- `[alpha_modulator.py:AlphaModulator]` `alpha_bounded = 2.0 * tanh(alpha_raw / 2.0)`; `forward` divides `H` by `max(float(H_max), 1.0)` and clamps `rho` to `[self.eps, 2.0]` before multiplying by `logit_scale`.
- `[fractal_path.py:quadrant_paths]` raises `ValueError` on shape mismatch; `max_level == 0` returns empty trailing dimension `(0,)`. `[fractal_path.py:quadrant_paths_from_regions]` and `[fractal_path.py:hilbert_order_from_boxes]` require trailing dim `4`, clamp `gx, gy` to `[0, grid_size - 1]`, and use `stable=True` for `argsort`.
- `[fractal_path.py:rotation_directions]` uses saturating cumsum clamped to `[0, 3]`; `[fractal_path.py:common_ancestor_depth]` accepts optional `depths` to mask invalid prefixes and `[fractal_path.py:lca_attention_bias]` zeroes the diagonal on a cloned `[B, 1, N, N]` float32 tensor.
- `[fractal_rope.py:DirectionAwareSubspacedRoPE.__init__]` enforces `dim % 2 == 0`, `max_level >= 1`, `dim % max_level == 0`, and `dim_per_subspace >= 2` even; both `[fractal_rope.py:DirectionAwareSubspacedRoPE.forward]` and `[fractal_rope.py:Cartesian2DRoPE.apply_rotation]` execute rotations in `float32` under `torch.amp.autocast(..., enabled=False)` and cast back to input dtype.
- `[hilbert_entmax.py:entmax_1_5]` clamps logits to `[-LOGIT_BOUND, LOGIT_BOUND]` (`LOGIT_BOUND = LOGIT_CLAMP_BOUND`); `[hilbert_entmax.py:_Entmax15.backward]` clamps denominator to `min=1e-12`; `[hilbert_entmax.py:_EntmaxGradFirewall.backward]` maps NaN to `0.0`, `±inf` to `±LOGIT_BOUND`, and clamps to `[-LOGIT_BOUND, LOGIT_BOUND]`; `[hilbert_entmax.py:HilbertOrderedEntmaxSplitter.forward]` masks `depths < 0` with `-1.0e4` before `topk`.
- `[hilbert_splitter.py:gumbel_ste]` and `[_gumbel_ste_with_indices]` clamp uniform noise to `[EPS, 1.0 - EPS]` and temperature to `min=TEMPERATURE_MIN`; `[hilbert_splitter.py:HilbertScoreSmoother.__init__]` initializes Conv1d `(k=5, p=2)` as identity; `[hilbert_splitter.py:HilbertOptimalSplitter.select_topk_ste]` forces hard mode when `not self.training` and uses `self.k = HMFT_K_HARD_GLOBAL_POOL`.
- `[pattern_encoder.py:HilbertPatternEncoder.__init__]` raises `ValueError` for even window sizes; `forward` raises `ValueError` if `order.shape[-1] != length`.
- `[manifold_attention.py:attention_mask_from_depths]` requires 2D `depths`, marks `depths >= 0` valid, forces slot 0 (`CLS`) valid when `S > 0`, and fills masked positions with `ATTENTION_MASK_FILL` (`-1e4`). `[manifold_attention.py:ManifoldNativeAttention]` splits head dims into 1/4 physical (`Cartesian2DRoPE`) and 3/4 topological (`DirectionAwareSubspacedRoPE`) and uses `F.scaled_dot_product_attention(..., is_causal=False, scale=dim_head**-0.5)`.
- `[patch_embed.py:sampling_ratio]` maps `d <= 2 -> 1`, `2 < d <= 4 -> 2`, `d > 4 -> 4`; `[patch_embed.py:fpn_level]` maps `d <= 2 -> fpn_levels - 1`, `2 < d <= 4 -> min(1, fpn_levels - 1)`, `d > 4 -> 0`. `[patch_embed.py:HilbertNativePatchEmbed]` sets `fpn_conv[0] = nn.Identity()`, instantiates `rope_fractal` only when C4 holds, reserves slot 0 for CLS, enforces box min width/height `0.5`, and clamps depths to `[-1, max_level]`.
- `[swiglu.py:SwiGLUFFN.__init__]` rounds `hidden_dim` up to a multiple of `TENSOR_CORE_ALIGNMENT` (`64`); `[swiglu.py:AdaptiveFractalFeedForward]` applies `self.norm(x)` before the FFN without adding a residual and ignores `levels_info`.
- `[transformer_block.py:FractalTransformerBlock]` initializes `_residual_gate` weights to zero, falls back to `weight[0]` when `levels_info` is `None` or empty, and scales both attention and FFN residuals by the same depth gate.
- `[fractal_vit.py:LogitsClamp]` clamps to `[-LOGIT_CLAMP_BOUND, LOGIT_CLAMP_BOUND]`; `[fractal_vit.py:pool_tokens]` rejects missing `split_probs` when `mode == "weighted"`; `[fractal_vit.py:FractalCurveViT]` validates `patch_embed.max_level == max_level`, computes R7-A `H` strictly over valid tokens (`depths >= 0`), computes `logits = logit_clamp(raw_logits) * modulation` in `torch.float32`, returns `transformer_tokens=hidden[:, 1:]`, and bridges STE gradients in `forward_scored`.

## Side Effects
- `[fractal_rope.py:DirectionAwareSubspacedRoPE]` registers a forward hook `_diagnostics_forward_hook` in `__init__`; when `self.training and self._enable_diagnostics`, populates `self._diagnostic_cache` with GPU tensors; `embed_output` triggers `.detach().cpu().item()` host sync and clears the cache.
- `[hilbert_entmax.py:_EntmaxGradFirewall.backward]` mutates `nonfinite_grad_count` buffer in-place via `ctx.counter.add_(...)`.
- `[hilbert_splitter.py:gumbel_ste]` / `[_gumbel_ste_with_indices]` advance RNG via `torch.rand_like` when `hard=False and uniform is None`; `set_temperature` mutates `self.temperature`; `split_results_from_mask` performs host sync via `.tolist()` and `int(...)`.
- `[pattern_encoder.py:HilbertPatternEncoder.forward]` calls `nn.functional.dropout` when `self.dropout > 0`.
- `[patch_embed.py:HilbertNativePatchEmbed]` registers backward `nan_to_num` hooks on trainable parameters in `__init__`, converts non-`channels_last` images via `_ensure_channels_last`, and lazily imports `torchvision.ops.roi_align` and `core.levels_info.LevelsInfo`.
- `[fractal_vit.py:FractalCurveViT]` removes old handles and registers backward `nan_to_num` hooks on all trainable parameters in `__init__`; `forward_image` and `forward_scored` set `stats.shared_features`.

## Verification
- Run: `uv run pytest` (or `.venv/bin/pytest` if `uv` is not on `PATH`)
