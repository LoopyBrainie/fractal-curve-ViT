#!/usr/bin/env bash
# Phase 1 Tiny-ImageNet (64x64) Track A 单变量消融串行矩阵（Colab L4）
set -euo pipefail

DATA_DIR="${DATA_DIR:-/content/data/tiny-imagenet-200}"
RUN_ROOT="${RUN_ROOT:-/content/drive/MyDrive/fractal_vit_runs/phase1}"
EPOCHS="${EPOCHS:-300}"
BATCH_SIZE="${BATCH_SIZE:-128}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/content/inductor_cache}"
mkdir -p "$RUN_ROOT" "$TORCHINDUCTOR_CACHE_DIR"

CONFIGS=(
  "a0_uniform64"
  "a1_fractal64"
  "a2_rho_0.0"
  "a2_rho_0.25"
  "a2_rho_0.50"
  "a2_rho_0.75"
  "a1_fractal64_measure"
  "a3_divisive_rms"
  "a3_pyramid_conv"
  "a3_tree_bias"
  "a3_measure_bias"
  "a3_film_off"
  "a3_film_depth"
  "a4_uniform256"
)

for cfg in "${CONFIGS[@]}"; do
  echo "=== Phase 1: $cfg ==="
  python3 benchmarks/run_phase1_ablation.py \
    --dataset tiny-imagenet-200 \
    --data_dir "$DATA_DIR" \
    --config "$cfg" \
    --aug clean \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --output_dir "$RUN_ROOT/$cfg" \
    --resume auto \
    --save_every 10 \
    --compile
done
