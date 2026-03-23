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

# facebook/vjepa2-vitl-fpc16-256-ssv2
# facebook/vjepa2-vitl-fpc64-256
MODEL_NAME="${MODEL_NAME:-facebook/vjepa2-vitl-fpc16-256-ssv2}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
IMG_SIZE="${IMG_SIZE:-224}"
VIDEO_FRAMES="${VIDEO_FRAMES:-16}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_WORKERS="${NUM_WORKERS:-16}"
VAL_RATIO="${VAL_RATIO:-0.15}"
SEED="${SEED:-42}"

MAX_EPOCHS="${MAX_EPOCHS:-20}"
LR="${LR:-3e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
OPTIMIZER="${OPTIMIZER:-adamw}"
SGD_MOMENTUM="${SGD_MOMENTUM:-0.9}"
DROPOUT="${DROPOUT:-0.2}"
LABEL_SMOOTHING="${LABEL_SMOOTHING:-0}"

DEVICE_IDS="${DEVICE_IDS:-2}"
DEVICES="${DEVICES:-1}"
ACCELERATOR="${ACCELERATOR:-auto}"
PRECISION="${PRECISION:-16-mixed}"
MATMUL_PRECISION="${MATMUL_PRECISION:-high}"
GRAD_CLIP_VAL="${GRAD_CLIP_VAL:-1.0}"
ACCUMULATE_GRAD_BATCHES="${ACCUMULATE_GRAD_BATCHES:-4}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-vjepa_$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-runs/${EXPERIMENT_NAME}}"
LOG_DIR="${LOG_DIR:-${OUT_ROOT}/logs}"
CKPT_DIR="${CKPT_DIR:-${OUT_ROOT}/checkpoints_vjepa}"

if [[ -n "$DEVICE_IDS" ]]; then
  export CUDA_VISIBLE_DEVICES="$DEVICE_IDS"
  echo "[INFO] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi

if [[ ! -d "$DATA_DIR" ]]; then
  echo "[ERROR] DATA_DIR not found: $DATA_DIR"
  exit 1
fi

mkdir -p "$OUT_ROOT" "$LOG_DIR" "$CKPT_DIR"

CMD=(
  "$PYTHON_BIN" -m src.train_vjepa
  --data_dir "$DATA_DIR"
  --model_name "$MODEL_NAME"
  --img_size "$IMG_SIZE"
  --video_frames "$VIDEO_FRAMES"
  --batch_size "$BATCH_SIZE"
  --num_workers "$NUM_WORKERS"
  --val_ratio "$VAL_RATIO"
  --seed "$SEED"
  --lr "$LR"
  --weight_decay "$WEIGHT_DECAY"
  --optimizer "$OPTIMIZER"
  --sgd_momentum "$SGD_MOMENTUM"
  --dropout "$DROPOUT"
  --label_smoothing "$LABEL_SMOOTHING"
  --max_epochs "$MAX_EPOCHS"
  --accelerator "$ACCELERATOR"
  --devices "$DEVICES"
  --precision "$PRECISION"
  --matmul_precision "$MATMUL_PRECISION"
  --grad_clip_val "$GRAD_CLIP_VAL"
  --accumulate_grad_batches "$ACCUMULATE_GRAD_BATCHES"
  --log_dir "$LOG_DIR"
  --ckpt_dir "$CKPT_DIR"
)

if [[ "$TRUST_REMOTE_CODE" == "1" ]]; then
  CMD+=(--trust_remote_code)
fi

echo "[INFO] Running: ${CMD[*]}"
"${CMD[@]}"

echo "[INFO] Done. Outputs under: $OUT_ROOT"
