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

# videomae
# /workspace/stable_classification/runs/videomae_20260311_183802/checkpoints_videomae/epochepoch=12-val_loglossval_logloss=0.02369.ckpt
TEACHER_CKPT="${TEACHER_CKPT:-/workspace/stable_classification/runs/vjepa_20260321_184233/checkpoints_vjepa/epochepoch=16-val_loglossval_logloss=0.00014.ckpt}"
TEACHER_TYPE="${TEACHER_TYPE:-vjepa}"
FRONT_BACKBONE="${FRONT_BACKBONE:-eva02_base_patch16_clip_224}"
TOP_BACKBONE="${TOP_BACKBONE:-efficientnet_b0}"
PROJ_DIM="${PROJ_DIM:-512}"
IMG_SIZE="${IMG_SIZE:-224}"
VIDEO_FRAMES="${VIDEO_FRAMES:-16}"
BATCH_SIZE="${BATCH_SIZE:-16}"
NUM_WORKERS="${NUM_WORKERS:-16}"
SEED="${SEED:-42}"

LR="${LR:-3e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
OPTIMIZER="${OPTIMIZER:-adamw}"
SGD_MOMENTUM="${SGD_MOMENTUM:-0.9}"
DROPOUT="${DROPOUT:-0.3}"
LABEL_SMOOTHING="${LABEL_SMOOTHING:-0}"
KD_ALPHA="${KD_ALPHA:-0.5}"
KD_TEMPERATURE="${KD_TEMPERATURE:-1.0}"
ENABLE_MOTION_MULTITASK="${ENABLE_MOTION_MULTITASK:-0}"
MOTION_TARGETS_CSV="${MOTION_TARGETS_CSV:-${DATA_DIR}/motion_targets.csv}"
EXTRACT_MOTION_TARGETS="${EXTRACT_MOTION_TARGETS:-0}"
AUX_MOTION_WEIGHT="${AUX_MOTION_WEIGHT:-0.20}"
AUX_ONSET_WEIGHT="${AUX_ONSET_WEIGHT:-0.10}"
AUX_SEVERITY_WEIGHT="${AUX_SEVERITY_WEIGHT:-0.10}"
USE_PRESET="${USE_PRESET:-1}"

ENABLE_VJEPA_ALIGN="${ENABLE_VJEPA_ALIGN:-1}"
EXTRACT_VJEPA_FEATURES="${EXTRACT_VJEPA_FEATURES:-0}"
VJEPA_MODEL_NAME="${VJEPA_MODEL_NAME:-facebook/vjepa2-vitl-fpc64-256}"
VJEPA_FEATURE_DIR="${VJEPA_FEATURE_DIR:-${DATA_DIR}/vjepa_features}"
VJEPA_FEATURE_DIM="${VJEPA_FEATURE_DIM:-0}"
VJEPA_WEIGHT="${VJEPA_WEIGHT:-0.10}"
VJEPA_IMG_SIZE="${VJEPA_IMG_SIZE:-224}"
VJEPA_VIDEO_FRAMES="${VJEPA_VIDEO_FRAMES:-16}"
VJEPA_BATCH_SIZE="${VJEPA_BATCH_SIZE:-16}"
VJEPA_NUM_WORKERS="${VJEPA_NUM_WORKERS:-16}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-1}"
OVERWRITE_VJEPA_FEATURES="${OVERWRITE_VJEPA_FEATURES:-0}"
MAX_EPOCHS="${MAX_EPOCHS:-15}"

ACCELERATOR="${ACCELERATOR:-gpu}"
DEVICES="${DEVICES:-1}"
DEVICE_IDS="${DEVICE_IDS:-0}"
PRECISION="${PRECISION:-32}"
MATMUL_PRECISION="${MATMUL_PRECISION:-high}"
GRAD_CLIP_VAL="${GRAD_CLIP_VAL:-2.0}"
ACCUMULATE_GRAD_BATCHES="${ACCUMULATE_GRAD_BATCHES:-1}"

N_FOLDS="${N_FOLDS:-5}"
TRAIN_SOURCES="${TRAIN_SOURCES:-train,dev}"
INFER_BATCH_SIZE="${INFER_BATCH_SIZE:-64}"
INFER_NUM_WORKERS="${INFER_NUM_WORKERS:-4}"

ENABLE_OOF_POSTPROCESS="${ENABLE_OOF_POSTPROCESS:-1}"
EXTRA_OOF_CSVS="${EXTRA_OOF_CSVS:-}"
EXTRA_TEST_CSVS="${EXTRA_TEST_CSVS:-}"
EXTRA_MODEL_NAMES="${EXTRA_MODEL_NAMES:-}"
POSTPROCESS_MAX_ITER="${POSTPROCESS_MAX_ITER:-300}"
POSTPROCESS_LR="${POSTPROCESS_LR:-0.05}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-twoview_kd_cv_$(date +%Y%m%d_%H%M%S)}_jepa_jepa"
OUT_ROOT="${OUT_ROOT:-runs/${EXPERIMENT_NAME}}"
LOG_DIR="${LOG_DIR:-${OUT_ROOT}/logs}"
CKPT_DIR="${CKPT_DIR:-${OUT_ROOT}/unused_single_run_checkpoints}"
FOLD_METRICS_PATH="${FOLD_METRICS_PATH:-${OUT_ROOT}/fold_metrics.csv}"
OOF_PATH="${OOF_PATH:-${OUT_ROOT}/oof_predictions.csv}"
SUBMISSION_PATH="${SUBMISSION_PATH:-${OUT_ROOT}/submission_twoview_kd_cv.csv}"
POSTPROCESS_SUBMISSION_PATH="${POSTPROCESS_SUBMISSION_PATH:-${OUT_ROOT}/submission_twoview_kd_cv_postprocessed.csv}"
POSTPROCESS_REPORT_JSON="${POSTPROCESS_REPORT_JSON:-${OUT_ROOT}/postprocess_report.json}"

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

mkdir -p "$OUT_ROOT" "$LOG_DIR"

CMD=(
  "$PYTHON_BIN" -m src.train_twoview_kd_cv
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
  --n_folds "$N_FOLDS"
  --train_sources "$TRAIN_SOURCES"
  --out_root "$OUT_ROOT"
  --experiment_name "$EXPERIMENT_NAME"
  --fold_metrics_path "$FOLD_METRICS_PATH"
  --oof_path "$OOF_PATH"
  --submission_path "$SUBMISSION_PATH"
  --infer_batch_size "$INFER_BATCH_SIZE"
  --infer_num_workers "$INFER_NUM_WORKERS"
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

echo "[INFO] Running: ${CMD[*]}"
"${CMD[@]}"

if [[ "$ENABLE_OOF_POSTPROCESS" == "1" ]]; then
  OOF_CSVS="$OOF_PATH"
  TEST_CSVS="$SUBMISSION_PATH"
  MODEL_NAMES="current"

  if [[ -n "$EXTRA_OOF_CSVS" ]]; then
    OOF_CSVS="$OOF_CSVS,$EXTRA_OOF_CSVS"
  fi
  if [[ -n "$EXTRA_TEST_CSVS" ]]; then
    TEST_CSVS="$TEST_CSVS,$EXTRA_TEST_CSVS"
  fi
  if [[ -n "$EXTRA_MODEL_NAMES" ]]; then
    MODEL_NAMES="$MODEL_NAMES,$EXTRA_MODEL_NAMES"
  fi

  echo "[INFO] Running OOF postprocess"
  "$PYTHON_BIN" -m src.postprocess_oof_ensemble \
    --oof_csvs "$OOF_CSVS" \
    --test_csvs "$TEST_CSVS" \
    --model_names "$MODEL_NAMES" \
    --out_csv "$POSTPROCESS_SUBMISSION_PATH" \
    --report_json "$POSTPROCESS_REPORT_JSON" \
    --max_iter "$POSTPROCESS_MAX_ITER" \
    --lr "$POSTPROCESS_LR"
fi

echo "[INFO] Done. Outputs under: $OUT_ROOT"
echo "[INFO] Fold metrics: $FOLD_METRICS_PATH"
echo "[INFO] OOF: $OOF_PATH"
echo "[INFO] Submission: $SUBMISSION_PATH"
if [[ "$ENABLE_OOF_POSTPROCESS" == "1" ]]; then
  echo "[INFO] Postprocessed submission: $POSTPROCESS_SUBMISSION_PATH"
  echo "[INFO] Postprocess report: $POSTPROCESS_REPORT_JSON"
fi
