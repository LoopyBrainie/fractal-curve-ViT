# fractal_curve_vit

## Overview
Top-level Python package for the reconstructed FractalCurveViT architecture. Exposes the public model entrypoint (`FractalCurveViT`, `TrainingStats`), AMP/CUDA training helpers (`training.py`), and three strictly layered subpackages (`core/`, `models/`, `utils/`).

## Interface
- `[__init__.py:FractalCurveViT]` re-exported from `fractal_curve_vit.models.fractal_vit` in `__all__`.
- `[__init__.py:TrainingStats]` re-exported from `fractal_curve_vit.models.fractal_vit` in `__all__`.
- `[training.py:fractal_grad_scaler]` `(enabled: bool = True, device: str | None = None) -> torch.amp.GradScaler | None` (reads `GRAD_SCALER_INIT_SCALE`, `GRAD_SCALER_GROWTH_INTERVAL`, `GRAD_SCALER_BACKOFF_FACTOR` from `core/constants.py`).
- `[training.py:configure_cuda]` `() -> None`.
- Subdirectories:
  - `./core/README.md` — L1 Foundation T3 constants, three-tier contract (`core/contract.py`), static Hilbert LUT, Hilbert curve bijections, `LevelsInfo`, `R12AuxLoss`, and `SafeSoftplus`.
  - `./models/README.md` — L2/L3/L4 modules (`FractalCurveViT`, `ManifoldNativeAttention`, dual RoPE, H1SS/H-Entmax splitters, `HilbertNativePatchEmbed`, `HilbertPatternEncoder`, `SwiGLUFFN`, `FractalTransformerBlock`, `AlphaModulator`).
  - `./utils/README.md` — Diagnostics, numerical guards, and dynamic-shape bucketing (`CLSAttentionTracker`, `GradientFlowMonitor`, `LazyDiagnostics`, `NaNGuard`, `ShapeStabilizer`).

## Invariants
- One-way layer dependency DAG enforced by `tests/math_invariance/test_architecture_gates_v3.py`: `core/` imports only `core/`; `models/` imports only `core/` and `models/`; `utils/` imports only `core/` and `utils/`.
- `[training.py:fractal_grad_scaler]` reads `GRAD_SCALER_INIT_SCALE` (`2048.0`), `GRAD_SCALER_GROWTH_INTERVAL` (`500`), and `GRAD_SCALER_BACKOFF_FACTOR` (`0.5`) from `core/constants.py` rather than PyTorch defaults (`65536` / `2000`).
- `[training.py:fractal_grad_scaler]` returns `None` when `enabled` is `False` and omits the positional `device` argument when `device` is `None`.
- `[training.py:configure_cuda]` is a no-op when `torch.cuda.is_available()` is `False`.

## Side Effects
- `[training.py:configure_cuda]` when `torch.cuda.is_available()` is `True`, mutates global backend state by setting `torch.backends.cuda.matmul.allow_tf32 = True`, `torch.backends.cudnn.allow_tf32 = True`, and `torch.backends.cudnn.benchmark = True`.
- See child contracts (`./core/README.md`, `./models/README.md`, `./utils/README.md`) for module-level buffers, backward hooks, RNG advancement, and diagnostic host-sync boundaries.

## Verification
- Run: `uv run pytest` (or `.venv/bin/pytest` if `uv` is not on `PATH`)
