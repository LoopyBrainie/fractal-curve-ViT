# fractal_curve_vit

## Overview
Top-level Python package for the reconstructed FractalCurveViT architecture. Exposes the public model entrypoint (`FractalCurveViT`, `TrainingStats`), config contract re-exports and presets (`FractalViTConfig`, `fractal_vit_config`, `vit_baseline_config`), the AMP/CUDA training closure (`training.py`), and three strictly layered subpackages (`core/`, `models/`, `utils/`).

## Interface
- `[__init__.py:__all__]` exports exactly five symbols, all re-exported from `fractal_curve_vit.models.fractal_vit`: `FractalCurveViT`, `FractalViTConfig` (canonical definition in `core/contract.py`), `TrainingStats`, `fractal_vit_config`, `vit_baseline_config`.
- `[training.py:fractal_grad_scaler]` `(enabled: bool = True, device: str | None = None) -> torch.amp.GradScaler | None` (reads `GRAD_SCALER_INIT_SCALE`, `GRAD_SCALER_GROWTH_INTERVAL`, `GRAD_SCALER_BACKOFF_FACTOR` from `core/constants.py`).
- `[training.py:configure_cuda]` `() -> None`.
- `[training.py:build_param_groups]` `(model: nn.Module, weight_decay: float = 0.05) -> list[dict[str, Any]]` (decay / no_decay split; skips `requires_grad=False`).
- `[training.py:build_warmup_cosine_scheduler]` `(optimizer, total_steps, warmup_steps=0, min_lr_ratio=0.01) -> LambdaLR`.
- `[training.py:train_step]` `(model, optimizer, images, targets, *, criterion=F.cross_entropy, aux_loss=None, scaler=None, nan_guard=None, amp_dtype=None, progress=0.0, current_lr=None, base_lr=GRAD_CLIP_BASE_LR) -> dict[str, float | bool]` (unwraps DDP/`torch.compile`, reads LR from optimizer when `current_lr is None`, rejects `enable_nan_grad_hooks=True` with `NaNGuard`, updates persistent 0-D `temperature` buffer in-place, calls `model(images)`).
- `[training.py:eval_step]` `(model, images, targets, *, criterion=F.cross_entropy, amp_dtype=None) -> dict[str, Any]` (restores `model.training` in `try/finally`, returns rank-local `loss`/`top1`/`top5`/`depth_distribution` via `batch_depth_distribution`).
- `[training.py:save_checkpoint]` / `[training.py:load_checkpoint]` (pure tensor/primitive dicts, `weights_only=True`, `config=dataclasses.asdict(...)`).
- Subdirectories:
  - `./core/README.md` — L1 Foundation T3 constants, three-tier contract (`core/contract.py`), static Hilbert LUT, Hilbert curve bijections, `LevelsInfo`, `R12AuxLoss`, and `SafeSoftplus`.
  - `./models/README.md` — L2/L3/L4 modules (`FractalCurveViT`, `ManifoldNativeAttention`, dual RoPE, H1SS/H-Entmax splitters, `HilbertNativePatchEmbed`, `HilbertPatternEncoder`, `SwiGLUFFN`, `FractalTransformerBlock`, `AlphaModulator`).
  - `./utils/README.md` — Diagnostics, numerical guards, and dynamic-shape bucketing (`CLSAttentionTracker`, `GradientFlowMonitor`, `LazyDiagnostics`, `NaNGuard`, `ShapeStabilizer`).

## Invariants
- One-way layer dependency DAG enforced by `tests/math_invariance/test_architecture_gates_v3.py`: `core/` imports only `core/`; `models/` imports only `core/` and `models/`; `utils/` imports only `core/` and `utils/`.
- `[training.py:fractal_grad_scaler]` reads `GRAD_SCALER_INIT_SCALE` (`2048.0`), `GRAD_SCALER_GROWTH_INTERVAL` (`500`), and `GRAD_SCALER_BACKOFF_FACTOR` (`0.5`) from `core/constants.py` rather than PyTorch defaults (`65536` / `2000`).
- `[training.py:fractal_grad_scaler]` returns `None` when `enabled` is `False` and omits the positional `device` argument when `device` is `None`.
- `[training.py:configure_cuda]` is a no-op when `torch.cuda.is_available()` is `False`.
- `[training.py:build_param_groups]` marks a parameter no_decay iff `param.ndim < 2`, name ends with `.bias`, or name contains any of `_NO_DECAY_SUBSTRINGS` (`cls_token`, `delta_theta`, `_residual_gate`, `depth_bias`, `smoother.conv.weight`); only non-empty groups are returned.
- `[training.py:train_step]` FP32 islands: `autocast` wraps only `model(images)`; task loss is computed outside autocast on `stats.logits.to(torch.float32)`; the aux branch casts `candidate_scores`/`soft_probs` to float32 before `soft_depth_distribution` and `aux_loss`. Gradient clipping (`dynamic_grad_clip_norm(resolved_lr, base_lr)`, where `resolved_lr` falls back to `optimizer.param_groups[0]["lr"]` when `current_lr is None`) runs after `scaler.unscale_(optimizer)`; the NaN-skip path (`nan_guard.is_healthy` False) zeroes grads, calls `scaler.update()` only when a scaler exists, and returns `skipped=True` without clipping or `optimizer.step`.

## Side Effects
- `[training.py:configure_cuda]` when `torch.cuda.is_available()` is `True`, mutates global backend state by setting `torch.backends.cuda.matmul.allow_tf32 = True`, `torch.backends.cudnn.allow_tf32 = True`, and `torch.backends.cudnn.benchmark = True`.
- `[training.py:train_step]` is an explicit host boundary: `.item()` on `splitter.temperature.detach()` (after in-place `set_temperature(temp_t)`, or on `temp_t` when no `set_temperature` exists), `dynamic_grad_clip_norm(...)`, and the returned loss/grad-norm dict entries; mutates `candidate_splitter.temperature` in-place, optimizer/grad state (`zero_grad(set_to_none=True)`, `clip_grad_norm_`, `step`), and `GradScaler` state (`scale`/`unscale_`/`update`).
- `[training.py:eval_step]` temporarily switches `model.eval()` and restores `model.training` in `try/finally`; executes `.item()`/`.tolist()` host syncs for `loss`, `top1`, `top5`, and `depth_distribution`.
- `[training.py:save_checkpoint]` creates parent directories (`mkdir(parents=True, exist_ok=True)`) and writes a checkpoint file to disk; `[training.py:load_checkpoint]` restores global RNG state via `torch.set_rng_state` and (when CUDA is available) `torch.cuda.set_rng_state_all`.
- See child contracts (`./core/README.md`, `./models/README.md`, `./utils/README.md`) for module-level buffers, backward hooks, RNG advancement, and diagnostic host-sync boundaries.

## Verification
- Run: `uv run pytest` (or `.venv/bin/pytest` if `uv` is not on `PATH`)
