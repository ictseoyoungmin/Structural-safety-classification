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

# TEACHER_CKPT="${TEACHER_CKPT:-/workspace/stable_classification/runs/videomae_20260311_183802/checkpoints_videomae/epochepoch=12-val_loglossval_logloss=0.02369.ckpt}"
# TEACHER_TYPE="${TEACHER_TYPE:-videomae}"
TEACHER_CKPT="${TEACHER_CKPT:-/workspace/stable_classification/runs/vjepa_20260321_184233/checkpoints_vjepa/epochepoch=16-val_loglossval_logloss=0.00014.ckpt}"
TEACHER_TYPE="${TEACHER_TYPE:-vjepa}"
FRONT_BACKBONE="${FRONT_BACKBONE:-eva02_base_patch16_clip_224}"
TOP_BACKBONE="${TOP_BACKBONE:-efficientnet_b0}"
USE_FRONT_BACKBONE_FOR_TOP="${USE_FRONT_BACKBONE_FOR_TOP:-1}"
PROJ_DIM="${PROJ_DIM:-512}"
IMG_SIZE="${IMG_SIZE:-224}"
VIDEO_FRAMES="${VIDEO_FRAMES:-16}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-16}"
SEED="${SEED:-42}"
INCLUDE_DEV_IN_TRAIN="${INCLUDE_DEV_IN_TRAIN:-1}"
DEV_TRAIN_FRACTION="${DEV_TRAIN_FRACTION:-0.5}"

DEVICE_IDS="${DEVICE_IDS:-2}"

LR="${LR:-3e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
OPTIMIZER="${OPTIMIZER:-adamw}"
SGD_MOMENTUM="${SGD_MOMENTUM:-0.9}"
DROPOUT="${DROPOUT:-0.3}"
LABEL_SMOOTHING="${LABEL_SMOOTHING:-0}"
KD_ALPHA="${KD_ALPHA:-0.5}"
KD_TEMPERATURE="${KD_TEMPERATURE:-1.0}"
MAX_EPOCHS="${MAX_EPOCHS:-30}"
USE_PRESET="${USE_PRESET:-1}"

ENABLE_MOTION_MULTITASK="${ENABLE_MOTION_MULTITASK:-0}"
MOTION_TARGETS_CSV="${MOTION_TARGETS_CSV:-${DATA_DIR}/motion_targets.csv}"
EXTRACT_MOTION_TARGETS="${EXTRACT_MOTION_TARGETS:-0}"
AUX_MOTION_WEIGHT="${AUX_MOTION_WEIGHT:-0.20}"
AUX_ONSET_WEIGHT="${AUX_ONSET_WEIGHT:-0.10}"
AUX_SEVERITY_WEIGHT="${AUX_SEVERITY_WEIGHT:-0.10}"

ENABLE_VJEPA_ALIGN="${ENABLE_VJEPA_ALIGN:-1}"
EXTRACT_VJEPA_FEATURES="${EXTRACT_VJEPA_FEATURES:-0}"
VJEPA_MODEL_NAME="${VJEPA_MODEL_NAME:-facebook/vjepa2-vitl-fpc64-256}"
VJEPA_FEATURE_DIR="${VJEPA_FEATURE_DIR:-${DATA_DIR}/vjepa_features}"
VJEPA_FEATURE_DIM="${VJEPA_FEATURE_DIM:-0}"
VJEPA_WEIGHT="${VJEPA_WEIGHT:-0.10}"
VJEPA_IMG_SIZE="${VJEPA_IMG_SIZE:-224}"
VJEPA_VIDEO_FRAMES="${VJEPA_VIDEO_FRAMES:-16}"
VJEPA_BATCH_SIZE="${VJEPA_BATCH_SIZE:-4}"
VJEPA_NUM_WORKERS="${VJEPA_NUM_WORKERS:-4}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
OVERWRITE_VJEPA_FEATURES="${OVERWRITE_VJEPA_FEATURES:-0}"

ACCELERATOR="${ACCELERATOR:-auto}"
DEVICES="${DEVICES:-1}"
PRECISION="${PRECISION:-32}"
MATMUL_PRECISION="${MATMUL_PRECISION:-high}"
GRAD_CLIP_VAL="${GRAD_CLIP_VAL:-1.0}"
ACCUMULATE_GRAD_BATCHES="${ACCUMULATE_GRAD_BATCHES:-1}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-twoview_kd_$(date +%Y%m%d_%H%M%S)}_jepa_jepa_dev_partial_same_backbone"
OUT_ROOT="${OUT_ROOT:-runs/${EXPERIMENT_NAME}}"
LOG_DIR="${LOG_DIR:-${OUT_ROOT}/logs}"
CKPT_DIR="${CKPT_DIR:-${OUT_ROOT}/checkpoints_twoview_kd}"
INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-64}"
INFER_NUM_WORKERS="${INFER_NUM_WORKERS:-4}"
OUT_CSV="${OUT_CSV:-${OUT_ROOT}/submission_twoview_kd.csv}"

if [[ "$USE_FRONT_BACKBONE_FOR_TOP" == "1" ]]; then
  TOP_BACKBONE="$FRONT_BACKBONE"
  echo "[INFO] Using FRONT_BACKBONE for TOP_BACKBONE: $TOP_BACKBONE"
fi

if [[ -n "$DEVICE_IDS" ]]; then
  export CUDA_VISIBLE_DEVICES="$DEVICE_IDS"
  echo "[INFO] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi

if [[ ! -d "$DATA_DIR" ]]; then
  echo "[ERROR] DATA_DIR not found: $DATA_DIR"
  exit 1
fi
if [[ ! -f "$TEACHER_CKPT" ]]; then
  echo "[ERROR] TEACHER_CKPT not found: $TEACHER_CKPT"
  exit 1
fi

mkdir -p "$OUT_ROOT" "$LOG_DIR" "$CKPT_DIR"

find_latest_ckpt() {
  local ckpt_dir="$1"
  local latest=""
  if [[ -d "$ckpt_dir" ]]; then
    latest="$(ls -1t "$ckpt_dir"/*.ckpt 2>/dev/null | head -n 1 || true)"
  fi
  echo "$latest"
}

CMD=(
  "$PYTHON_BIN" -m src.train_twoview_kd
  --data_dir "$DATA_DIR"
  --teacher_ckpt "$TEACHER_CKPT"
  --teacher_type "$TEACHER_TYPE"
  --front_backbone "$FRONT_BACKBONE"
  --top_backbone "$TOP_BACKBONE"
  --proj_dim "$PROJ_DIM"
  --img_size "$IMG_SIZE"
  --video_frames "$VIDEO_FRAMES"
  --batch_size "$BATCH_SIZE"
  --num_workers "$NUM_WORKERS"
  --seed "$SEED"
  --lr "$LR"
  --weight_decay "$WEIGHT_DECAY"
  --optimizer "$OPTIMIZER"
  --sgd_momentum "$SGD_MOMENTUM"
  --dropout "$DROPOUT"
  --label_smoothing "$LABEL_SMOOTHING"
  --kd_alpha "$KD_ALPHA"
  --kd_temperature "$KD_TEMPERATURE"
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

if [[ "$USE_PRESET" == "1" ]]; then
  CMD+=(--use_preset)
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

if [[ "$ENABLE_VJEPA_ALIGN" == "1" && "$EXTRACT_VJEPA_FEATURES" == "1" ]]; then
  EXTRACT_CMD=(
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
    EXTRACT_CMD+=(--trust_remote_code)
  fi
  if [[ "$OVERWRITE_VJEPA_FEATURES" == "1" ]]; then
    EXTRACT_CMD+=(--overwrite)
  fi
  echo "[INFO] Extracting V-JEPA features: ${EXTRACT_CMD[*]}"
  "${EXTRACT_CMD[@]}"
fi

if [[ "$ENABLE_VJEPA_ALIGN" == "1" ]]; then
  CMD+=(
    --enable_vjepa_align
    --vjepa_feature_dir "$VJEPA_FEATURE_DIR"
    --vjepa_feature_dim "$VJEPA_FEATURE_DIM"
    --vjepa_weight "$VJEPA_WEIGHT"
  )
fi

if [[ "$INCLUDE_DEV_IN_TRAIN" == "1" ]]; then
  CMD+=(--include_dev_in_train --dev_train_fraction "$DEV_TRAIN_FRACTION")
fi

echo "[INFO] Running: ${CMD[*]}"
"${CMD[@]}"

BEST_CKPT="$(find_latest_ckpt "$CKPT_DIR")"
if [[ -z "$BEST_CKPT" ]]; then
  echo "[WARN] No checkpoint found in $CKPT_DIR, skipping inference"
else
  echo "[INFO] Running test inference with best checkpoint: $BEST_CKPT"
  "$PYTHON_BIN" -m src.infer_twoview_kd \
    --data_dir "$DATA_DIR" \
    --student_ckpt "$BEST_CKPT" \
    --img_size "$IMG_SIZE" \
    --batch_size "$INFER_BATCH_SIZE" \
    --num_workers "$INFER_NUM_WORKERS" \
    --accelerator "$ACCELERATOR" \
    --out_csv "$OUT_CSV"
fi

echo "[INFO] Done. Outputs under: $OUT_ROOT"
