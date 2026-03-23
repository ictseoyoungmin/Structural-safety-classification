#!/usr/bin/env bash
set -euo pipefail

# End-to-end training pipeline:
# 1) (optional) teacher training with train-only video
# 2) student training (optional KD)
# 3) (optional) temperature calibration on dev
#
# Usage:
#   bash full_train.sh
#   BACKBONE=vit_small_patch14_dinov2.lvd142m PRECISION=bf16-mixed bash full_train.sh
#   RUN_TEACHER=0 ENABLE_KD=0 bash full_train.sh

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

# Model / training defaults (safe strong baseline)
BACKBONE="${BACKBONE:-convnext_small}"
FUSION="${FUSION:-concat}" #["concat", "concat_diff_prod", "cross_attention"]
TOKEN_DIM="${TOKEN_DIM:-384}"
IMG_SIZE="${IMG_SIZE:-224}"
VIDEO_FRAMES="${VIDEO_FRAMES:-8}"
NUM_WORKERS="${NUM_WORKERS:-16}"
SEED="${SEED:-42}"
ACCELERATOR="${ACCELERATOR:-auto}"
DEVICES="${DEVICES:-2}"
DEVICE_IDS="${DEVICE_IDS:-0,1}"
PRECISION="${PRECISION:-16-mixed}"
MATMUL_PRECISION="${MATMUL_PRECISION:-high}"

if [[ -n "$DEVICE_IDS" ]]; then
  export CUDA_VISIBLE_DEVICES="$DEVICE_IDS"
  echo "[INFO] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi

# Teacher
RUN_TEACHER="${RUN_TEACHER:-1}"
TEACHER_BATCH_SIZE="${TEACHER_BATCH_SIZE:-8}"
TEACHER_MAX_EPOCHS="${TEACHER_MAX_EPOCHS:-15}"
TEACHER_LR="${TEACHER_LR:-1e-4}"
TEACHER_WEIGHT_DECAY="${TEACHER_WEIGHT_DECAY:-1e-4}"
TEACHER_OPTIMIZER="${TEACHER_OPTIMIZER:-sgd}"
TEACHER_SGD_MOMENTUM="${TEACHER_SGD_MOMENTUM:-0.9}"
TEACHER_DROPOUT="${TEACHER_DROPOUT:-0.2}"
TEACHER_LABEL_SMOOTHING="${TEACHER_LABEL_SMOOTHING:-0.0}"
TEACHER_VAL_RATIO="${TEACHER_VAL_RATIO:-0.15}"
TEACHER_GRAD_CLIP_VAL="${TEACHER_GRAD_CLIP_VAL:-1.0}"
TEACHER_ACCUMULATE_GRAD_BATCHES="${TEACHER_ACCUMULATE_GRAD_BATCHES:-1}"

# Student
RUN_STUDENT="${RUN_STUDENT:-1}"
STUDENT_BATCH_SIZE="${STUDENT_BATCH_SIZE:-16}"
STUDENT_MAX_EPOCHS="${STUDENT_MAX_EPOCHS:-20}"
STUDENT_LR="${STUDENT_LR:-1e-4}"
STUDENT_WEIGHT_DECAY="${STUDENT_WEIGHT_DECAY:-1e-4}"
STUDENT_OPTIMIZER="${STUDENT_OPTIMIZER:-sgd}"
STUDENT_SGD_MOMENTUM="${STUDENT_SGD_MOMENTUM:-0.9}"
STUDENT_DROPOUT="${STUDENT_DROPOUT:-0.2}"
STUDENT_LABEL_SMOOTHING="${STUDENT_LABEL_SMOOTHING:-0.05}"
STUDENT_GRAD_CLIP_VAL="${STUDENT_GRAD_CLIP_VAL:-8.0}"
STUDENT_ACCUMULATE_GRAD_BATCHES="${STUDENT_ACCUMULATE_GRAD_BATCHES:-1}"

# KD
ENABLE_KD="${ENABLE_KD:-1}"
TEACHER_CKPT="${TEACHER_CKPT:-}"
KD_ALPHA="${KD_ALPHA:-0.7}"
KD_TEMPERATURE="${KD_TEMPERATURE:-2.0}"
ENABLE_MOTION_MULTITASK="${ENABLE_MOTION_MULTITASK:-0}"
EXTRACT_MOTION_TARGETS="${EXTRACT_MOTION_TARGETS:-0}"
MOTION_TARGETS_CSV="${MOTION_TARGETS_CSV:-${DATA_DIR}/motion_targets.csv}"
AUX_MOTION_WEIGHT="${AUX_MOTION_WEIGHT:-0.20}"
AUX_ONSET_WEIGHT="${AUX_ONSET_WEIGHT:-0.10}"
AUX_SEVERITY_WEIGHT="${AUX_SEVERITY_WEIGHT:-0.10}"
ENABLE_LATENT_ALIGN="${ENABLE_LATENT_ALIGN:-1}"
LATENT_ALIGN_WEIGHT="${LATENT_ALIGN_WEIGHT:-0.10}"
EXPLAINER_BACKBONE="${EXPLAINER_BACKBONE:-vit_small_patch16_224}"

# Output layout
EXPERIMENT_NAME="${EXPERIMENT_NAME:-exp_$(date +%Y%m%d_%H%M%S)}"
OUT_ROOT="${OUT_ROOT:-runs/${EXPERIMENT_NAME}}"
LOG_DIR="${LOG_DIR:-${OUT_ROOT}/logs}"
TEACHER_CKPT_DIR="${TEACHER_CKPT_DIR:-${OUT_ROOT}/checkpoints_teacher}"
STUDENT_CKPT_DIR="${STUDENT_CKPT_DIR:-${OUT_ROOT}/checkpoints_student}"

# Optional calibration after student train
CALIBRATE_AFTER_TRAIN="${CALIBRATE_AFTER_TRAIN:-1}"
CALIB_BATCH_SIZE="${CALIB_BATCH_SIZE:-64}"
CALIB_MAX_ITER="${CALIB_MAX_ITER:-80}"
TEMPERATURE_JSON="${TEMPERATURE_JSON:-${OUT_ROOT}/temperature.json}"

if [[ ! -d "$DATA_DIR" ]]; then
  echo "[ERROR] DATA_DIR not found: $DATA_DIR"
  exit 1
fi

mkdir -p "$OUT_ROOT" "$LOG_DIR" "$TEACHER_CKPT_DIR" "$STUDENT_CKPT_DIR"

find_latest_ckpt() {
  local ckpt_dir="$1"
  local latest=""
  if [[ -d "$ckpt_dir" ]]; then
    latest="$(ls -1t "$ckpt_dir"/*.ckpt 2>/dev/null | head -n 1 || true)"
  fi
  echo "$latest"
}

if [[ "$RUN_TEACHER" == "1" ]]; then
  echo "[INFO] Step 1/3: Train teacher"
  "$PYTHON_BIN" -m src.train_teacher \
    --data_dir "$DATA_DIR" \
    --backbone "$BACKBONE" \
    --fusion "$FUSION" \
    --img_size "$IMG_SIZE" \
    --video_frames "$VIDEO_FRAMES" \
    --batch_size "$TEACHER_BATCH_SIZE" \
    --num_workers "$NUM_WORKERS" \
    --val_ratio "$TEACHER_VAL_RATIO" \
    --seed "$SEED" \
    --lr "$TEACHER_LR" \
    --weight_decay "$TEACHER_WEIGHT_DECAY" \
    --optimizer "$TEACHER_OPTIMIZER" \
    --sgd_momentum "$TEACHER_SGD_MOMENTUM" \
    --dropout "$TEACHER_DROPOUT" \
    --label_smoothing "$TEACHER_LABEL_SMOOTHING" \
    --max_epochs "$TEACHER_MAX_EPOCHS" \
    --accelerator "$ACCELERATOR" \
    --devices "$DEVICES" \
    --precision "$PRECISION" \
    --matmul_precision "$MATMUL_PRECISION" \
    --grad_clip_val "$TEACHER_GRAD_CLIP_VAL" \
    --accumulate_grad_batches "$TEACHER_ACCUMULATE_GRAD_BATCHES" \
    --log_dir "$LOG_DIR" \
    --ckpt_dir "$TEACHER_CKPT_DIR"
fi

if [[ -z "$TEACHER_CKPT" ]]; then
  TEACHER_CKPT="$(find_latest_ckpt "$TEACHER_CKPT_DIR")"
fi

STUDENT_CMD=(
  "$PYTHON_BIN" -m src.train_student
  --data_dir "$DATA_DIR"
  --backbone "$BACKBONE"
  --fusion "$FUSION"
  --token_dim "$TOKEN_DIM"
  --img_size "$IMG_SIZE"
  --video_frames "$VIDEO_FRAMES"
  --batch_size "$STUDENT_BATCH_SIZE"
  --num_workers "$NUM_WORKERS"
  --seed "$SEED"
  --lr "$STUDENT_LR"
  --weight_decay "$STUDENT_WEIGHT_DECAY"
  --optimizer "$STUDENT_OPTIMIZER"
  --sgd_momentum "$STUDENT_SGD_MOMENTUM"
  --dropout "$STUDENT_DROPOUT"
  --label_smoothing "$STUDENT_LABEL_SMOOTHING"
  --max_epochs "$STUDENT_MAX_EPOCHS"
  --accelerator "$ACCELERATOR"
  --devices "$DEVICES"
  --precision "$PRECISION"
  --matmul_precision "$MATMUL_PRECISION"
  --grad_clip_val "$STUDENT_GRAD_CLIP_VAL"
  --accumulate_grad_batches "$STUDENT_ACCUMULATE_GRAD_BATCHES"
  --log_dir "$LOG_DIR"
  --ckpt_dir "$STUDENT_CKPT_DIR"
)

if [[ "$ENABLE_KD" == "1" ]]; then
  if [[ -z "$TEACHER_CKPT" ]]; then
    echo "[ERROR] ENABLE_KD=1 but no teacher checkpoint found."
    echo "        Set TEACHER_CKPT=/path/to/teacher.ckpt or RUN_TEACHER=1"
    exit 1
  fi
  if [[ ! -f "$TEACHER_CKPT" ]]; then
    echo "[ERROR] TEACHER_CKPT not found: $TEACHER_CKPT"
    exit 1
  fi
  STUDENT_CMD+=(
    --teacher_ckpt "$TEACHER_CKPT"
    --kd_alpha "$KD_ALPHA"
    --kd_temperature "$KD_TEMPERATURE"
  )
fi

if [[ "$ENABLE_MOTION_MULTITASK" == "1" ]]; then
  STUDENT_CMD+=(
    --enable_motion_multitask
    --motion_targets_csv "$MOTION_TARGETS_CSV"
    --aux_motion_weight "$AUX_MOTION_WEIGHT"
    --aux_onset_weight "$AUX_ONSET_WEIGHT"
    --aux_severity_weight "$AUX_SEVERITY_WEIGHT"
  )
  if [[ "$EXTRACT_MOTION_TARGETS" == "1" ]]; then
    STUDENT_CMD+=(--extract_motion_targets)
  fi
fi

if [[ "$ENABLE_LATENT_ALIGN" == "1" ]]; then
  STUDENT_CMD+=(
    --enable_latent_align
    --latent_align_weight "$LATENT_ALIGN_WEIGHT"
    --explainer_backbone "$EXPLAINER_BACKBONE"
  )
fi

if [[ "$RUN_STUDENT" == "1" ]]; then
  echo "[INFO] Step 2/3: Train student"
  echo "[INFO] Running: ${STUDENT_CMD[*]}"
  "${STUDENT_CMD[@]}"
fi

if [[ "$CALIBRATE_AFTER_TRAIN" == "1" ]]; then
  STUDENT_CKPT="$(find_latest_ckpt "$STUDENT_CKPT_DIR")"
  if [[ -z "$STUDENT_CKPT" ]]; then
    echo "[WARN] Skipping calibration: no student checkpoint found in $STUDENT_CKPT_DIR"
  else
    echo "[INFO] Step 3/3: Calibrate temperature"
    "$PYTHON_BIN" -m src.calibrate \
      --data_dir "$DATA_DIR" \
      --student_ckpt "$STUDENT_CKPT" \
      --img_size "$IMG_SIZE" \
      --batch_size "$CALIB_BATCH_SIZE" \
      --num_workers "$NUM_WORKERS" \
      --accelerator "$ACCELERATOR" \
      --max_iter "$CALIB_MAX_ITER" \
      --out_json "$TEMPERATURE_JSON"
  fi
fi

echo "[INFO] Done. Outputs under: $OUT_ROOT"
