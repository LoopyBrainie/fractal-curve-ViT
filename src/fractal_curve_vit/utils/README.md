# utils

## Overview
Diagnostic, numerical-guard, and dynamic-shape utility layer for `fractal_curve_vit`. Houses `CLSAttentionTracker`, `GradientFlowMonitor`, `LazyDiagnostics`, `NaNGuard`, and `ShapeStabilizer`. Depends only on `core/` and peer modules inside `utils/` (never imports `models/` or `training.py`).

## Interface
- `[cls_attention.py:CLSDepthAttentionResult]` (`depth_mass`, `link_broken`), `[cls_attention.py:compute_cls_depth_attention]`, `[cls_attention.py:CLSAttentionTracker]` (`record`, buffers `depth0_history`, `all_depths_history`, `history_count`, attribute `diagnostics: LazyDiagnostics`; imports `DEPTH0_THRESHOLD` from `core/constants.py`)
- `[gradient_monitor.py:sanitize_grad]`, `[gradient_monitor.py:GradientFlowMonitor]` (`__init__(model, enabled=True, capacity=64, *, attach_sanitize_hooks=False)`, `attach`, `close`, `record`, `generate_table`, buffers `grad_norm_history`, `grad_max_history`, `grad_zero_count`, `total_samples`; imports `DEAD_GRAD_NORM`, `GRAD_CLAMP_BOUND` from `core/constants.py`)
- `[lazy_diagnostics.py:LazyDiagnostics]` (`__slots__ = ("_model", "_filled")`, `_ensure_filled`, `__repr__`, `__getitem__`, `get`, `__bool__`, `__contains__`, `__iter__`, `keys`, `values`, `items`)
- `[nan_guard.py:NaNGuard]` (`__init__(model=None, skip_on_nan=True, check_frequency=1)`, `is_healthy(loss, model=None) -> bool`, attributes `step_count`, `issue_count`, `nan_count`, `inf_count`)
- `[shape_stabilizer.py:ShapeStabilizer]` (defaults sourced from `core/constants.py:SHAPE_LOW_FREQ_BUCKETS` / `SHAPE_HIGH_FREQ_BUCKETS`, `get_nearest_bucket`, `pad_to_bucket`, `pad_coordinates`, `extra_repr`, non-persistent buffers `low_freq_buckets`, `high_freq_buckets`, `buckets`)

## Invariants
- `[cls_attention.py:compute_cls_depth_attention]` excludes `depths < 0` via `valid = depths >= 0`, clamps indices to `[0, max_level]` before `F.one_hot`, and sets `link_broken = depth_mass[:, 0] < threshold`.
- `[cls_attention.py:CLSAttentionTracker]` writes ring buffer slot `self.history_count % self.capacity`; `_fill_lazy_diagnostics` reads `last_slot = (self.history_count - 1).clamp(min=0) % self.capacity`.
- `[gradient_monitor.py:sanitize_grad]` unconditionally applies `torch.nan_to_num(grad, nan=0.0, posinf=1.0, neginf=-1.0)` and clamps to `[-GRAD_CLAMP_BOUND, GRAD_CLAMP_BOUND]`.
- `[gradient_monitor.py:GradientFlowMonitor.record]` skips `grad is None` or `grad.numel() == 0`, counts dead nodes where `norm < DEAD_GRAD_NORM`, and writes slot `self.total_samples % self.capacity`; `generate_table` guards denominator with `total_samples.clamp(min=1)`.
- `[lazy_diagnostics.py:LazyDiagnostics]` performs only two Python assignments in `__init__` (`_model`, `_filled = False`); `_ensure_filled` invokes `self._model._fill_lazy_diagnostics(self)` strictly when `self._filled is False`.
- `[nan_guard.py:NaNGuard]` raises `ValueError` if `check_frequency < 1`; skips checks when `step_count % check_frequency != 0`; returns `not (skip_on_nan and issue_count > 0)` on detected non-finite values; performs a single batched `torch.isfinite` check across gradients on healthy steps and stops at the first NaN/Inf gradient otherwise.
- `[shape_stabilizer.py:ShapeStabilizer]` raises `ValueError` if bucket sequences are not ascending; registers buckets with `persistent=False`; clamps `torch.searchsorted` index to `max=self._num_buckets - 1`; `pad_to_bucket` and `pad_coordinates` always output fixed length `self._max_bucket` (truncating or right-padding with `0`/`-1`, preserving `coordinates.dtype`).

## Side Effects
- `[cls_attention.py:CLSAttentionTracker.record]` mutates ring buffers `depth0_history`, `all_depths_history`, increments `history_count`, assigns `self._latest`, and resets `_filled` / `diagnostics._filled` to `False`; `_fill_lazy_diagnostics` writes the dict to both `target._filled` and `self._filled`.
- `[gradient_monitor.py:GradientFlowMonitor]` registers/removes backward hooks (`sanitize_grad`) on trainable `model.parameters()` via `attach()`/`close()` only when `enabled=True` and `attach_sanitize_hooks=True` (default `False`, read-only observation); `record()` mutates ring buffers and counters.
- `[lazy_diagnostics.py:LazyDiagnostics._ensure_filled]` delegates to `self._model._fill_lazy_diagnostics(self)` on first access via any dunder/dict view method.
- `[nan_guard.py:NaNGuard.is_healthy]` increments `step_count` and issue counters (`issue_count`, `nan_count`, `inf_count`) and executes `.item()` host sync on `isfinite`/`isnan`/`isinf`.
- `[shape_stabilizer.py:ShapeStabilizer.extra_repr]` calls `.tolist()` on `low_freq_buckets` and `high_freq_buckets` (host sync if non-CPU).

## Verification
- Run: `uv run pytest` (or `.venv/bin/pytest` if `uv` is not on `PATH`)
