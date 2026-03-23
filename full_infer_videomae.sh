#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_DIR="${DATA_DIR:-/data/open/stable_clsf_dataset}"

CACHE_ROOT="${CACHE_ROOT:-/data/.cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$CACHE_ROOT}"
export HF_HOME="${HF_HOME:-$CACHE_ROOT/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export TORCH_HOME="${TORCH_HOME:-$CACHE_ROOT/torch}"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$TORCH_HOME"
echo "[INFO] CACHE_ROOT=$CACHE_ROOT"

IMG_SIZE="${IMG_SIZE:-224}"
VIDEO_FRAMES="${VIDEO_FRAMES:-16}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
ACCELERATOR="${ACCELERATOR:-auto}"
DEVICE_IDS="${DEVICE_IDS:-}"

OUT_ROOT="${OUT_ROOT:-}"
CKPT_DIR="${CKPT_DIR:-}"
MODEL_CKPT="${MODEL_CKPT:-}"
OUT_CSV="${OUT_CSV:-submission_videomae.csv}"

if [[ -n "$DEVICE_IDS" ]]; then
  export CUDA_VISIBLE_DEVICES="$DEVICE_IDS"
  echo "[INFO] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi

find_latest_ckpt() {
  local dir_path="$1"
  local latest=""
  if [[ -d "$dir_path" ]]; then
    latest="$(ls -1t "$dir_path"/*.ckpt 2>/dev/null | head -n 1 || true)"
  fi
  echo "$latest"
}

if [[ -z "$MODEL_CKPT" ]]; then
  if [[ -n "$CKPT_DIR" ]]; then
    MODEL_CKPT="$(find_latest_ckpt "$CKPT_DIR")"
  elif [[ -n "$OUT_ROOT" ]]; then
    MODEL_CKPT="$(find_latest_ckpt "$OUT_ROOT/checkpoints_videomae")"
  else
    MODEL_CKPT="$(find_latest_ckpt "checkpoints_videomae")"
  fi
fi

if [[ -z "$MODEL_CKPT" || ! -f "$MODEL_CKPT" ]]; then
  echo "[ERROR] MODEL_CKPT not found: $MODEL_CKPT"
  exit 1
fi

"$PYTHON_BIN" -m src.infer_videomae \
  --data_dir "$DATA_DIR" \
  --model_ckpt "$MODEL_CKPT" \
  --img_size "$IMG_SIZE" \
  --video_frames "$VIDEO_FRAMES" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --accelerator "$ACCELERATOR" \
  --out_csv "$OUT_CSV"

echo "[INFO] Saved submission: $OUT_CSV"
