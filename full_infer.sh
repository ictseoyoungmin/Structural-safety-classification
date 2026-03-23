#!/usr/bin/env bash
set -euo pipefail

# Inference pipeline:
# 1) (optional) calibrate temperature using dev split
# 2) run test inference and write submission CSV
#
# Usage:
#   bash full_infer.sh
#   STUDENT_CKPT=/path/to/student.ckpt OUT_CSV=submission_v2.csv bash full_infer.sh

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
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
ACCELERATOR="${ACCELERATOR:-auto}"
DEVICE_IDS="${DEVICE_IDS:-}"

if [[ -n "$DEVICE_IDS" ]]; then
  export CUDA_VISIBLE_DEVICES="$DEVICE_IDS"
  echo "[INFO] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi

# Where to locate checkpoint if not explicitly provided
EXPERIMENT_NAME="${EXPERIMENT_NAME:-}"
OUT_ROOT="${OUT_ROOT:-}"
STUDENT_CKPT_DIR="${STUDENT_CKPT_DIR:-}"
STUDENT_CKPT="${STUDENT_CKPT:-}"

CALIBRATE="${CALIBRATE:-1}"
CALIB_BATCH_SIZE="${CALIB_BATCH_SIZE:-64}"
CALIB_MAX_ITER="${CALIB_MAX_ITER:-80}"
TEMPERATURE_JSON="${TEMPERATURE_JSON:-temperature.json}"
OUT_CSV="${OUT_CSV:-submission.csv}"

if [[ ! -d "$DATA_DIR" ]]; then
  echo "[ERROR] DATA_DIR not found: $DATA_DIR"
  exit 1
fi

find_latest_ckpt() {
  local ckpt_dir="$1"
  local latest=""
  if [[ -d "$ckpt_dir" ]]; then
    latest="$(ls -1t "$ckpt_dir"/*.ckpt 2>/dev/null | head -n 1 || true)"
  fi
  echo "$latest"
}

# Resolve checkpoint location in descending priority.
if [[ -z "$STUDENT_CKPT" ]]; then
  if [[ -n "$STUDENT_CKPT_DIR" ]]; then
    STUDENT_CKPT="$(find_latest_ckpt "$STUDENT_CKPT_DIR")"
  elif [[ -n "$OUT_ROOT" ]]; then
    STUDENT_CKPT="$(find_latest_ckpt "$OUT_ROOT/checkpoints_student")"
  elif [[ -n "$EXPERIMENT_NAME" ]]; then
    STUDENT_CKPT="$(find_latest_ckpt "runs/${EXPERIMENT_NAME}/checkpoints_student")"
  else
    STUDENT_CKPT="$(find_latest_ckpt "checkpoints_student")"
  fi
fi

if [[ -z "$STUDENT_CKPT" ]]; then
  echo "[ERROR] Could not resolve STUDENT_CKPT."
  echo "        Provide STUDENT_CKPT=/path/to/student.ckpt"
  exit 1
fi
if [[ ! -f "$STUDENT_CKPT" ]]; then
  echo "[ERROR] STUDENT_CKPT not found: $STUDENT_CKPT"
  exit 1
fi

if [[ "$CALIBRATE" == "1" ]]; then
  echo "[INFO] Calibrating temperature on dev split"
  "$PYTHON_BIN" -m src.calibrate \
    --data_dir "$DATA_DIR" \
    --student_ckpt "$STUDENT_CKPT" \
    --img_size "$IMG_SIZE" \
    --batch_size "$CALIB_BATCH_SIZE" \
    --num_workers "$NUM_WORKERS" \
    --accelerator "$ACCELERATOR" \
    --max_iter "$CALIB_MAX_ITER" \
    --out_json "$TEMPERATURE_JSON"
else
  TEMPERATURE_JSON=""
fi

echo "[INFO] Running test inference"
INFER_CMD=(
  "$PYTHON_BIN" -m src.infer
  --data_dir "$DATA_DIR"
  --student_ckpt "$STUDENT_CKPT"
  --img_size "$IMG_SIZE"
  --batch_size "$BATCH_SIZE"
  --num_workers "$NUM_WORKERS"
  --accelerator "$ACCELERATOR"
  --out_csv "$OUT_CSV"
)
if [[ -n "$TEMPERATURE_JSON" ]]; then
  INFER_CMD+=(--temperature_json "$TEMPERATURE_JSON")
fi
"${INFER_CMD[@]}"

echo "[INFO] Saved submission: $OUT_CSV"
