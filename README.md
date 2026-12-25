# fractal-curve-ViT Blueprint

## System Overview
Reconstructed FractalCurveViT (V2/V3) PyTorch 2.12 codebase with strict mathematical invariance verification, one-way layered architecture (`core` → `models` / `utils`), and GPU-friendly execution (SDPA attention, FP32 rotations and logits, static LUT buffers, zero hot-path host syncs, zero `torch.compile` graph breaks).

Runtime dependencies in `pyproject.toml` are Python `~=3.13.0`, `torch==2.12.1`, and `torchvision==0.27.1` (from the `pytorch-cu130` index), with `pytest>=9.2.0` under the `dev` dependency group.

## Subdirectories & System Boundaries
- `src`: [./src/README.md](./src/README.md) - Source root containing the `fractal_curve_vit` package (`./src/fractal_curve_vit/README.md`), partitioned into:
  - `./src/fractal_curve_vit/core/README.md` - L1 Foundation (numerical constants, static Hilbert LUT, Hilbert curve bijections, `LevelsInfo`, `R12AuxLoss`, `SafeSoftplus`).
  - `./src/fractal_curve_vit/models/README.md` - L2/L3/L4 model layers (`FractalCurveViT`, `FractalViTConfig`, `QuadtreeCandidateGrid`, `RegionScorer`, `UniformGridGenerator`, dual RoPE, manifold-native SDPA attention, H1SS and ablation-only H-Entmax splitters, `HilbertNativePatchEmbed`, `HilbertPatternEncoder`, `SwiGLUFFN`, `FractalTransformerBlock`, `DropPath`, `AlphaModulator`).
  - `./src/fractal_curve_vit/utils/README.md` - Diagnostics, numerical guards, and dynamic-shape bucketing (`CLSAttentionTracker`, `GradientFlowMonitor`, `LazyDiagnostics`, `NaNGuard`, `ShapeStabilizer`).

## Global Invariants
- **Strict Layered DAG**: `core/` imports only `core/`; `models/` imports only `core/` and `models/`; `utils/` imports only `core/` and `utils/` (enforced by AST gate tests).
- **Single-Source Constants**: `EPS = 1e-6`, `TEMPERATURE_MIN = 0.3`, `LOGIT_CLAMP_BOUND = 10.0`, `GRAD_CLAMP_BOUND = 20.0`, `SCALE_CLAMP_BOUND = 15.0`, and `HMFT_K_HARD_GLOBAL_POOL = 8` are defined in `core/constants.py`.
- **No Discarded Modules**: `ConditionalLayerNorm`, `AdaptiveLayerNorm`, `ScaleAwareNorm`, `dual_path`, `DualPath`, and `TrainingStatsV2` are absent from `src/fractal_curve_vit/`.
- **Dynamo & Sync Discipline**: Zero `@torch._dynamo.disable` decorators and zero `lru_cache` usage in `src/`; hot-path modules avoid `.item()`/`.tolist()`, restricting host synchronization to explicit diagnostic/host boundaries (`embed_output`, `split_results_from_mask`, `extra_repr`, `NaNGuard.is_healthy`, and `training.py:train_step`).
- **Numerical Precision & Training Closure**: Both `DirectionAwareSubspacedRoPE` and 2D Axial `Cartesian2DRoPE` compute rotations in `float32` under `torch.amp.autocast(..., enabled=False)` and cast back to input dtype; `FractalCurveViT.forward` applies optional `final_norm`, clamps and scales `logits` in `torch.float32`; `R12AuxLoss` uses fixed positive buffers (`prior_type="uniform"`); built-in `nan_to_num` backward hooks default to off (`enable_nan_grad_hooks=False`) so `NaNGuard` and `GradScaler(2048.0, 500, 0.5)` observe raw non-finite gradients. `training.py` provides `build_param_groups` and `train_step` (FP32 `criterion` and `aux_loss` outside `autocast`).

## Global Side Effects
- `fractal_curve_vit.training.configure_cuda()` modifies global PyTorch CUDA/cuDNN backend flags (`allow_tf32`, `cudnn.benchmark`) when CUDA is available.
- `core/numerical_stability.py` maintains a module-level mutable `_nan_fix_counter` dict; `core/constants.py` allocates module-level `NEXT_DIR_TABLE` and `GEOM_MAP_TABLE` tensors at import time.
- `HilbertNativePatchEmbed` and `FractalCurveViT` optionally register backward `nan_to_num` tensor hooks on trainable parameters when `enable_nan_grad_hooks=True` (default `False`); `GradientFlowMonitor` registers them when attached; `DirectionAwareSubspacedRoPE` registers a forward hook for optional GPU diagnostic caching.
- `CLSAttentionTracker` and `GradientFlowMonitor` mutate registered buffers in-place during recording/backward; `_EntmaxGradFirewall` does so only when `enable_grad_firewall=True` (default `False`).

## System Verification
- Run: `uv run pytest` (or `.venv/bin/pytest` if `uv` is not on `PATH`)
- Graph integrity review: `.venv/bin/python tests/review/L3_graph_integrity/verify_graph_breaks.py`
- Shape stabilizer sync review: `.venv/bin/python tests/review/L2_math_equivalence/verify_shape_stabilizer_sync.py`

## Archive Bridge
Old code is preserved at tag `pre-reconstruction-baseline-v1` on
`github.com/LoopyBrainie/fractal-curve-tokenizer`.

To fetch the archive into this repo's object store:

```bash
git remote add archive https://github.com/LoopyBrainie/fractal-curve-tokenizer.git
git fetch archive pre-reconstruction-baseline-v1
```

To mount the archive as a read-only worktree (dual-window development):

```bash
git worktree add /tmp/legacy-fct archive/pre-reconstruction-baseline-v1
```

## Reconstruction Notes & Audit Docs
- See the old repo's `CLAUDE.md` § "Reconstruction Workflow" for the binding five-phase protocol (archive / new codebase / selective migration / dual-window development / pitfalls).
- Audit and provenance docs in this repository: `docs/ACCEPTANCE_AUDIT.md`, `docs/MIGRATION_AUDIT.md`, `docs/AXIOM_REFERENCE.md`, and `docs/SOURCE_PROVENANCE.md`.
- Note: `pyproject.toml` pins `torch==2.12.1` and `torchvision==0.27.1`; `ruff` / `mypy` remain optional dev tools not installed by default.
