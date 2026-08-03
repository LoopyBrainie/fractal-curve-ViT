# fractal-curve-ViT v2

Reconstruction target. Fresh scaffold — refactor in progress.

## Archive bridge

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

## Planned runtime deps (NOT installed)

| Package | Version | Source |
|---------|---------|--------|
| Python | ≥3.13 | `.python-version` |
| torch | 2.12.1 | `pytorch-cu130` index |
| torchvision | 0.27.1 | `pytorch-cu130` index |
| transformers | ≥5.14.0 | PyPI |

## Philosophy

Refactor first, manage deps later. `pyproject.toml` currently lists no runtime
dependencies; add them when a migrated module first requires them.

Dev tooling (ruff, mypy) is configured but **not installed**. Install via
`uv add --dev ruff mypy` when needed.

## Reconstruction protocol

See the old repo's `CLAUDE.md` § "Reconstruction Workflow" for the binding
five-phase protocol (archive / new codebase / selective migration / dual-window
development / pitfalls).
