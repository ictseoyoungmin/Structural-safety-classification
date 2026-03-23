#!/usr/bin/env bash
set -euo pipefail

# Usage examples:
#   bash train.sh
#   DATA_DIR=/data/open/stable_clsf_dataset MAX_EPOCHS=30 BATCH_SIZE=8 bash train.sh
#   TEACHER_CKPT=/workspace/stable_classification/checkpoints_teacher/best.ckpt bash train.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_DIR="${DATA_DIR:-/data/open/stable_clsf_dataset}"
BACKBONE="${BACKBONE:-convnext_small}"
IMG_SIZE="${IMG_SIZE:-384}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-4}"
MAX_EPOCHS="${MAX_EPOCHS:-20}"
ACCELERATOR="${ACCELERATOR:-auto}"
DEVICES="${DEVICES:-1}"
PRECISION="${PRECISION:-16-mixed}"
MATMUL_PRECISION="${MATMUL_PRECISION:-high}"
SEED="${SEED:-42}"
LOG_DIR="${LOG_DIR:-logs}"
CKPT_DIR="${CKPT_DIR:-checkpoints_student}"
TEACHER_CKPT="${TEACHER_CKPT:-}"
KD_ALPHA="${KD_ALPHA:-0.7}"
KD_TEMPERATURE="${KD_TEMPERATURE:-2.0}"
ENABLE_MOTION_MULTITASK="${ENABLE_MOTION_MULTITASK:-0}"
EXTRACT_MOTION_TARGETS="${EXTRACT_MOTION_TARGETS:-0}"
MOTION_TARGETS_CSV="${MOTION_TARGETS_CSV:-${DATA_DIR}/motion_targets.csv}"
AUX_MOTION_WEIGHT="${AUX_MOTION_WEIGHT:-0.20}"
AUX_ONSET_WEIGHT="${AUX_ONSET_WEIGHT:-0.10}"
AUX_SEVERITY_WEIGHT="${AUX_SEVERITY_WEIGHT:-0.10}"

if [[ ! -d "$DATA_DIR" ]]; then
  echo "[ERROR] DATA_DIR not found: $DATA_DIR"
  exit 1
fi

CMD=(
  python3 -m src.train_student
  --data_dir "$DATA_DIR"
  --backbone "$BACKBONE"
  --img_size "$IMG_SIZE"
  --batch_size "$BATCH_SIZE"
  --num_workers "$NUM_WORKERS"
  --max_epochs "$MAX_EPOCHS"
  --accelerator "$ACCELERATOR"
  --devices "$DEVICES"
  --precision "$PRECISION"
  --matmul_precision "$MATMUL_PRECISION"
  --seed "$SEED"
  --log_dir "$LOG_DIR"
  --ckpt_dir "$CKPT_DIR"
)

if [[ -n "$TEACHER_CKPT" ]]; then
  if [[ ! -f "$TEACHER_CKPT" ]]; then
    echo "[ERROR] TEACHER_CKPT not found: $TEACHER_CKPT"
    exit 1
  fi

  CMD+=(
    --teacher_ckpt "$TEACHER_CKPT"
    --kd_alpha "$KD_ALPHA"
    --kd_temperature "$KD_TEMPERATURE"
  )
fi

if [[ "$ENABLE_MOTION_MULTITASK" == "1" ]]; then
  CMD+=(
    --enable_motion_multitask
    --motion_targets_csv "$MOTION_TARGETS_CSV"
    --aux_motion_weight "$AUX_MOTION_WEIGHT"
    --aux_onset_weight "$AUX_ONSET_WEIGHT"
    --aux_severity_weight "$AUX_SEVERITY_WEIGHT"
  )
  if [[ "$EXTRACT_MOTION_TARGETS" == "1" ]]; then
    CMD+=(--extract_motion_targets)
  fi
fi

echo "[INFO] Running: ${CMD[*]}"
"${CMD[@]}"
