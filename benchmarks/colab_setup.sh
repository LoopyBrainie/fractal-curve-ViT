#!/usr/bin/env bash
# Colab L4 环境一键就绪脚本（不重装 PyTorch、不直读 Drive 碎文件、复用 Inductor 缓存）
set -euo pipefail

REPO_DIR="${REPO_DIR:-/content/fractal-curve-ViT}"
DATA_TAR_DIR="${DATA_TAR_DIR:-/content/drive/MyDrive/datasets}"
LOCAL_DATA_DIR="${LOCAL_DATA_DIR:-/content/data}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/content/inductor_cache}"
mkdir -p "$LOCAL_DATA_DIR" "$TORCHINDUCTOR_CACHE_DIR"

echo "[1/4] GPU & preinstalled PyTorch check"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python3 -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available())"

echo "[2/4] Install repo editable (--no-deps) + lightweight benchmark deps"
cd "$REPO_DIR"
pip install --no-deps -e .
pip install -q matplotlib

echo "[3/4] Stage datasets from Drive tarballs to local NVMe ($LOCAL_DATA_DIR)"
for name in tiny-imagenet-200 imagenet-100; do
  tar_path="$DATA_TAR_DIR/${name}.tar"
  dest="$LOCAL_DATA_DIR/$name"
  if [ -d "$dest/train" ]; then
    echo "  [skip] $dest already extracted"
  elif [ -f "$tar_path" ]; then
    echo "  [copy+extract] $tar_path -> $LOCAL_DATA_DIR"
    cp "$tar_path" "/tmp/${name}.tar"
    tar -xf "/tmp/${name}.tar" -C "$LOCAL_DATA_DIR"
    rm -f "/tmp/${name}.tar"
  else
    echo "  [missing] $tar_path not found (skipping)"
  fi
done

echo "[4/4] Ready. TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR"
