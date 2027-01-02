# utils

## Overview
Diagnostic and numerical-guard utility layer for `fractal_curve_vit`. Houses `GradientFlowMonitor`, `LazyDiagnostics`, and `NaNGuard`. Depends only on `core/` and peer modules inside `utils/` (never imports `models/` or `training.py`).

## Interface
- `[gradient_monitor.py:sanitize_grad]`, `[gradient_monitor.py:GradientFlowMonitor]` (`__init__(model, enabled=True, capacity=64, *, attach_sanitize_hooks=False)`, `attach`, `close`, `record`, `generate_table`, buffers `grad_norm_history`, `grad_max_history`, `grad_zero_count`, `total_samples`; imports `DEAD_GRAD_NORM`, `GRAD_CLAMP_BOUND` from `core/constants.py`).
- `[lazy_diagnostics.py:LazyDiagnostics]` (`__slots__ = ("_model", "_filled")`, `_ensure_filled`, `__repr__`, `__getitem__`, `get`, `__bool__`, `__contains__`, `__iter__`, `keys`, `values`, `items`).
- `[nan_guard.py:NaNGuard]` (`__init__(model=None, skip_on_nan=True, check_frequency=1)`, `is_healthy(loss, model=None) -> bool`, attributes `step_count`, `issue_count`, `nan_count`, `inf_count`).

## Invariants
- Depends only on `core/` and peer modules inside `utils/`.
- `[gradient_monitor.py:sanitize_grad]` applies `torch.nan_to_num(grad, nan=0.0, posinf=1.0, neginf=-1.0)` and clamps to `[-GRAD_CLAMP_BOUND, GRAD_CLAMP_BOUND]`.
- `[gradient_monitor.py:GradientFlowMonitor.record]` skips `grad is None` or empty tensors, counts dead nodes where `norm < DEAD_GRAD_NORM`, and writes ring buffer slot `self.total_samples % self.capacity`.
- `[lazy_diagnostics.py:LazyDiagnostics]` performs zero CPU sync in `__init__` and invokes `self._model._fill_lazy_diagnostics(self)` strictly on first access.
- `[nan_guard.py:NaNGuard]` raises `ValueError` if `check_frequency < 1`; performs a single batched `torch.isfinite` check on healthy steps and stops at the first non-finite gradient otherwise.

## Side Effects
- `[gradient_monitor.py:GradientFlowMonitor]` registers/removes backward hooks (`sanitize_grad`) only when `enabled=True` and `attach_sanitize_hooks=True` (default `False`).
- `[nan_guard.py:NaNGuard.is_healthy]` increments counters and executes `.item()` host sync on `isfinite`/`isnan`/`isinf` (whitelisted in `test_architecture_gates_v3.py`).

## Verification
- Run: `uv run pytest` (or `.venv/bin/pytest` if `uv` is not on `PATH`)
