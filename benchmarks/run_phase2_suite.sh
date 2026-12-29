#!/usr/bin/env bash
# Phase 2 ImageNet-100 (224x224) 双轨帕累托主表串行脚本（Colab L4）
set -euo pipefail

DATA_DIR="${DATA_DIR:-/content/data/imagenet-100}"
RUN_ROOT="${RUN_ROOT:-/content/drive/MyDrive/fractal_vit_runs/phase2}"
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-128}"
AUG="${AUG:-dyadic}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/content/inductor_cache}"
mkdir -p "$RUN_ROOT" "$TORCHINDUCTOR_CACHE_DIR"

CONFIGS=(
  "vit_p16_tiny"
  "convstem_vit_p16_tiny"
  "uniform_tiny_64"
  "uniform_tiny_256"
  "fractal_tiny_k64"
  "fractal_tiny_k130"
  "fractal_tiny_k196"
  "vit_p16_small"
  "convstem_vit_p16_small"
  "fractal_small_k64"
  "fractal_small_k130"
  "fractal_small_k196"
)

for cfg in "${CONFIGS[@]}"; do
  echo "=== Phase 2: $cfg ==="
  python3 benchmarks/run_phase2_pareto.py \
    --dataset imagenet-100 \
    --data_dir "$DATA_DIR" \
    --config "$cfg" \
    --aug "$AUG" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --output_dir "$RUN_ROOT/$cfg" \
    --resume auto \
    --save_every 10 \
    --compile
done
