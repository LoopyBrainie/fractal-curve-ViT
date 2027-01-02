# fractal_curve_vit

## Overview
Top-level Python package for the reconstructed V3 `FractalCurveViT` architecture. Exposes the public model entrypoint (`FractalCurveViT`, `TrainingStats`), config contract re-exports and presets (`FractalViTConfig`, `fractal_vit_config`, `vit_baseline_config`), the AMP/CUDA training and telemetry closure (`training.py`), and three strictly layered subpackages (`core/`, `models/`, `utils/`).

## Interface
- `[__init__.py:__all__]` exports exactly five symbols, all re-exported from `fractal_curve_vit.models.fractal_vit`: `FractalCurveViT`, `FractalViTConfig` (canonical definition in `core/contract.py`), `TrainingStats`, `fractal_vit_config`, `vit_baseline_config`.
- `[training.py:fractal_grad_scaler]` `(enabled: bool = True, device: str | None = None) -> torch.amp.GradScaler | None` (reads `GRAD_SCALER_INIT_SCALE`, `GRAD_SCALER_GROWTH_INTERVAL`, `GRAD_SCALER_BACKOFF_FACTOR` from `core/constants.py`).
- `[training.py:configure_cuda]` `() -> None`.
- `[training.py:build_param_groups]` `(model: nn.Module, weight_decay: float = DEFAULT_WEIGHT_DECAY) -> list[dict[str, Any]]` (exact partition `decay ⊔ no_decay == trainable_params` via `_NO_DECAY_MODULE_TYPES`, `no_weight_decay_params()`, `ndim < 2`, `.endswith('.bias')`).
- `[training.py:build_warmup_cosine_scheduler]` `(optimizer, total_steps, warmup_steps=0, min_lr_ratio=0.01) -> LambdaLR`.
- `[training.py:ModelEMA]` parameter-only EMA with dynamic warmup `d_t = min(decay, (1 + t) / (10 + t))` and `"__num_updates__"` persistence in `state_dict()` / `load_state_dict()`; `eval_model()` injects `TrainStepSchedule.canonical_eval()`.
- `[training.py:soft_target_cross_entropy]` `(logits, targets) -> Tensor` (FP32 CE supporting hard `[B]` and soft `[B, C]` targets).
- `[training.py:train_step]` `(model, optimizer, images, targets, *, criterion=soft_target_cross_entropy, scaler=None, nan_guard=None, amp_dtype=torch.bfloat16, schedule=None, max_grad_norm=DEFAULT_MAX_GRAD_NORM, m_eff=None) -> dict[str, float | bool]`.
- `[training.py:eval_step]` `(model, images, targets, *, criterion=soft_target_cross_entropy, amp_dtype=torch.bfloat16, m_eff=None) -> dict[str, Any]` (injects `canonical_eval()`, restores `model.training`, returns `loss`, `top1`, `top5`, `batch_size`, `num_pairs`, `depth_distribution`, `depth_counts`, `hard_pairwise_iou`, `spatial_kl`, `p_split_sum`, `max_soft_budget_err`, `eta_bet`, `n_eff`).
- `[training.py:compute_exact_tree_knapsack_eta_bet]` exact 3-level tree-knapsack DP variance capture efficiency `η_bet ∈ [0, 1]`.
- `[training.py:extract_model_telemetry]` `(model: nn.Module) -> dict[str, Any]` (host-boundary read-only snapshot of `depth_bias`, `rd_prior_weight`, `smoother_theta`, `smoother_w0`, `delta_mu_h_mean`).
- `[training.py:save_checkpoint]` / `[training.py:load_checkpoint]` (pure tensor/primitive dicts, `weights_only=True`).
- Subdirectories:
  - `./core/README.md` — L1 Foundation T3 constants, three-tier variable contract (`core/contract.py`), static 8-state D4 Hilbert LUT, Hilbert curve bijections, and numerical stability helpers.
  - `./models/README.md` — L2/L3/L4 modules (`FractalCurveViT`, `RadonNikodymMeasurePool`, `ManifoldNativeAttention`, centered dual RoPE, `HilbertOptimalSplitter`, `D4SymmetricSmoother2D`, `attach_ste2c_counterfactual`, `HilbertNativePatchEmbed`, `QuadtreeCandidateGrid`, `RegionScorer`, `AdaptiveFractalFeedForward`, `FractalTransformerBlock`).
  - `./utils/README.md` — Diagnostics, numerical guards, and dynamic-shape bucketing (`CLSAttentionTracker`, `GradientFlowMonitor`, `LazyDiagnostics`, `NaNGuard`, `ShapeStabilizer`).

## Invariants
- One-way layer dependency DAG enforced by `tests/math_invariance/test_architecture_gates_v3.py`: `core/` imports only `core/`; `models/` imports only `core/` and `models/`; `utils/` imports only `core/` and `utils/`.
- Zero `@torch._dynamo.disable`, zero `lru_cache`, `graph_break_count == 0`, and zero `.item()`/`.tolist()` outside `_ALLOWED_SYNC_FUNCS` (`utils/nan_guard.py:is_healthy`, `training.py:train_step`, `eval_step`, `extract_model_telemetry`, `load_state_dict`, `_compute_hard_pairwise_iou`, `_compute_depth_stratified_spatial_kl`).
- `[training.py:ModelEMA]` excludes buffers (e.g., `measure_beta`, `newton_tau`, `noise_scale`); `[training.py:ModelEMA.load_state_dict]` defaults `num_updates = 0` when loading legacy checkpoints without `"__num_updates__"`.
- `[training.py:_compute_depth_stratified_spatial_kl]` computes exact `q_hat = p_l / m_l` under `m_l > EPS`.

## Side Effects
- `[training.py:configure_cuda]` mutates global TF32 / cuDNN benchmark flags when CUDA is available.
- `[training.py:train_step]` updates schedule buffers in-place via `apply_step_schedule`, mutates optimizer/grad/scaler state, and performs host sync only for returned metrics.
- `[training.py:eval_step]` temporarily switches `model.eval()` and restores `model.training` in `try/finally`.
- `[training.py:save_checkpoint]` writes checkpoint files with `mkdir(parents=True, exist_ok=True)`; `[training.py:load_checkpoint]` restores RNG states.

## Verification
- Run: `uv run pytest` (or `.venv/bin/pytest` if `uv` is not on `PATH`)
