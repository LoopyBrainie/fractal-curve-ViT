#!/usr/bin/env bash
# Phase 1 Tiny-ImageNet (64x64) 3 阶带闸门实验矩阵（Colab L4）
set -euo pipefail

DATA_DIR="${DATA_DIR:-/content/data/tiny-imagenet-200}"
RUN_ROOT="${RUN_ROOT:-/content/drive/MyDrive/fractal_vit_runs/phase1}"
EPOCHS="${EPOCHS:-150}"
BATCH_SIZE="${BATCH_SIZE:-256}"
EMA_DECAY="${EMA_DECAY:-0.9996}"
SEED="${SEED:-42}"
AUG="${AUG:-dyadic}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/content/inductor_cache}"
mkdir -p "$RUN_ROOT" "$TORCHINDUCTOR_CACHE_DIR"

echo "=== Pre-Flight Dynamic Smoke Gate (10 ep) ==="
python3 benchmarks/run_phase1_ablation.py \
  --dataset tiny-imagenet-200 \
  --data_dir "$DATA_DIR" \
  --config a1_h1ss_measure_dual \
  --aug "$AUG" \
  --epochs 10 \
  --batch_size "$BATCH_SIZE" \
  --ema_decay "$EMA_DECAY" \
  --seed "$SEED" \
  --gate_check \
  --compile \
  --output_dir "$RUN_ROOT/gate_10ep_check"

TIER1_CONFIGS=(
  "a0_fair_cls"
  "a0_fair_film"
  "a1_h1ss_cls"
  "a1_h1ss_measure_phys"
  "a1_h1ss_measure_dual"
)

TIER2_CONFIGS=(
  "a1_k49_measure_dual"
  "a1_k76_measure_dual"
)

for cfg in "${TIER1_CONFIGS[@]}" "${TIER2_CONFIGS[@]}"; do
  echo "=== Phase 1: $cfg ==="
  python3 benchmarks/run_phase1_ablation.py \
    --dataset tiny-imagenet-200 \
    --data_dir "$DATA_DIR" \
    --config "$cfg" \
    --aug "$AUG" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --ema_decay "$EMA_DECAY" \
    --seed "$SEED" \
    --output_dir "$RUN_ROOT/$cfg" \
    --resume auto \
    --save_every 10 \
    --compile
done
