#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
DATA_DIR="${DATA_DIR:-/data/open/stable_clsf_dataset}"
MODEL_CKPT="${MODEL_CKPT:?MODEL_CKPT is required}"
IMG_SIZE="${IMG_SIZE:-224}"
VIDEO_FRAMES="${VIDEO_FRAMES:-16}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
ACCELERATOR="${ACCELERATOR:-auto}"
OUT_CSV="${OUT_CSV:-submission_vjepa.csv}"

if [[ ! -f "$MODEL_CKPT" ]]; then
  echo "[ERROR] MODEL_CKPT not found: $MODEL_CKPT"
  exit 1
fi

"$PYTHON_BIN" -m src.infer_vjepa \
  --data_dir "$DATA_DIR" \
  --model_ckpt "$MODEL_CKPT" \
  --img_size "$IMG_SIZE" \
  --video_frames "$VIDEO_FRAMES" \
  --batch_size "$BATCH_SIZE" \
  --num_workers "$NUM_WORKERS" \
  --accelerator "$ACCELERATOR" \
  --out_csv "$OUT_CSV"
