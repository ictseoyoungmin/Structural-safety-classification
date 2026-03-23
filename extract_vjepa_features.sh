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

VJEPA_MODEL_NAME="${VJEPA_MODEL_NAME:-facebook/vjepa2-vitl-fpc64-256}"
VJEPA_FEATURE_DIR="${VJEPA_FEATURE_DIR:-${DATA_DIR}/vjepa_features}"
VJEPA_IMG_SIZE="${VJEPA_IMG_SIZE:-224}"
VJEPA_VIDEO_FRAMES="${VJEPA_VIDEO_FRAMES:-16}"
VJEPA_BATCH_SIZE="${VJEPA_BATCH_SIZE:-4}"
VJEPA_NUM_WORKERS="${VJEPA_NUM_WORKERS:-4}"
ACCELERATOR="${ACCELERATOR:-gpu}"
USE_AMP="${USE_AMP:-1}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
OVERWRITE_VJEPA_FEATURES="${OVERWRITE_VJEPA_FEATURES:-0}"

CMD=(
  "$PYTHON_BIN" -m src.extract_vjepa_features
  --data_dir "$DATA_DIR"
  --model_name "$VJEPA_MODEL_NAME"
  --out_dir "$VJEPA_FEATURE_DIR"
  --img_size "$VJEPA_IMG_SIZE"
  --video_frames "$VJEPA_VIDEO_FRAMES"
  --batch_size "$VJEPA_BATCH_SIZE"
  --num_workers "$VJEPA_NUM_WORKERS"
  --accelerator "$ACCELERATOR"
)

if [[ "$TRUST_REMOTE_CODE" == "1" ]]; then
  CMD+=(--trust_remote_code)
fi
if [[ "$OVERWRITE_VJEPA_FEATURES" == "1" ]]; then
  CMD+=(--overwrite)
fi
if [[ "$USE_AMP" == "1" ]]; then
  CMD+=(--use_amp)
fi

echo "[INFO] Running: ${CMD[*]}"
"${CMD[@]}"
