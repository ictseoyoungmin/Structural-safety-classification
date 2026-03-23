# stable_classification

구조물 안정성(`stable` / `unstable`) 예측 프로젝트입니다. 현재 코드베이스는 다음 4개 경로를 중심으로 구성되어 있습니다.

- `VideoMAE` 기반 비디오 분류기
- `V-JEPA` 기반 비디오 분류기
- `front/top` 2-view 이미지 분류기
- 비디오 teacher를 이용한 `front/top` 2-view KD 학습

실험은 주로 `/workspace/stable_classification/*.sh` 스크립트로 실행합니다.

## 데이터 구조
기본 데이터 루트는 `/data/open/stable_clsf_dataset`입니다.

```text
/data/open/stable_clsf_dataset/
  train/<id>/front.png
  train/<id>/top.png
  train/<id>/simulation.mp4
  dev/<id>/front.png
  dev/<id>/top.png
  test/<id>/front.png
  test/<id>/top.png
  train.csv
  dev.csv
  sample_submission.csv
```

라벨 매핑은 다음과 같습니다.

- `unstable -> 0`
- `stable -> 1`

## 설치
`cu121` 기준 기본 설치:

```bash
cd /workspace/stable_classification
python3 -m pip install -r requirements.txt
```

현재 프로젝트는 `torch/torchvision`, `pytorch-lightning`, `timm`, `transformers`, `albumentations`를 사용합니다.

## 주요 스크립트
루트 스크립트:

- [full_train_videomae.sh](/workspace/stable_classification/full_train_videomae.sh)
- [full_infer_videomae.sh](/workspace/stable_classification/full_infer_videomae.sh)
- [full_train_vjepa.sh](/workspace/stable_classification/full_train_vjepa.sh)
- [full_infer_vjepa.sh](/workspace/stable_classification/full_infer_vjepa.sh)
- [full_train_twoview_image.sh](/workspace/stable_classification/full_train_twoview_image.sh)
- [full_train_twoview_kd.sh](/workspace/stable_classification/full_train_twoview_kd.sh)
- [full_train_twoview_kd_cv.sh](/workspace/stable_classification/full_train_twoview_kd_cv.sh)
- [extract_vjepa_features.sh](/workspace/stable_classification/extract_vjepa_features.sh)

주요 Python 엔트리포인트:

- [train_videomae.py](/workspace/stable_classification/src/train_videomae.py)
- [infer_videomae.py](/workspace/stable_classification/src/infer_videomae.py)
- [train_vjepa.py](/workspace/stable_classification/src/train_vjepa.py)
- [infer_vjepa.py](/workspace/stable_classification/src/infer_vjepa.py)
- [train_image_twoview.py](/workspace/stable_classification/src/train_image_twoview.py)
- [train_twoview_kd.py](/workspace/stable_classification/src/train_twoview_kd.py)
- [train_twoview_kd_cv.py](/workspace/stable_classification/src/train_twoview_kd_cv.py)
- [infer_twoview_kd.py](/workspace/stable_classification/src/infer_twoview_kd.py)
- [extract_vjepa_features.py](/workspace/stable_classification/src/extract_vjepa_features.py)
- [postprocess_oof_ensemble.py](/workspace/stable_classification/src/postprocess_oof_ensemble.py)

## 1. VideoMAE 비디오 분류기
`train/simulation.mp4`만 사용합니다.

학습:

```bash
cd /workspace/stable_classification
bash full_train_videomae.sh
```

추론:

```bash
MODEL_CKPT=runs/<exp>/checkpoints_videomae/<best>.ckpt bash full_infer_videomae.sh
```

대표 옵션:

- `MODEL_NAME`
- `IMG_SIZE`
- `VIDEO_FRAMES`
- `BATCH_SIZE`
- `OPTIMIZER`
- `LR`
- `MAX_EPOCHS`
- `DEVICE_IDS`, `DEVICES`

## 2. V-JEPA 비디오 분류기
`VideoMAE`와 같은 비디오 분류 경로이지만 teacher/backbone이 `V-JEPA`입니다.

학습:

```bash
cd /workspace/stable_classification
bash full_train_vjepa.sh
```

추론:

```bash
MODEL_CKPT=runs/<exp>/checkpoints_vjepa/<best>.ckpt bash full_infer_vjepa.sh
```

대표 옵션:

- `MODEL_NAME` 기본값: `facebook/vjepa2-vitl-fpc64-256`
- `TRUST_REMOTE_CODE=1`
- `IMG_SIZE`, `VIDEO_FRAMES`
- `BATCH_SIZE`, `LR`, `MAX_EPOCHS`

중요:

- `VJEPA2`는 현재 설치된 `torch/transformers` 조합에 따라 로딩 실패할 수 있습니다.
- `config.json`의 `model_type=vjepa2`를 지원하는 `transformers` 버전이 필요합니다.
- 버전 호환이 맞지 않으면 [train_vjepa.py](/workspace/stable_classification/src/train_vjepa.py) / [extract_vjepa_features.py](/workspace/stable_classification/src/extract_vjepa_features.py)에서 명시적인 에러를 출력합니다.

## 3. V-JEPA feature cache 추출
`train` 비디오에서 `V-JEPA` feature를 미리 추출하여 KD student의 부가 loss로 사용할 수 있습니다.

기본 저장 경로:

- `/data/open/stable_clsf_dataset/vjepa_features`

추출:

```bash
cd /workspace/stable_classification
bash extract_vjepa_features.sh
```

대표 옵션:

- `VJEPA_MODEL_NAME`
- `VJEPA_FEATURE_DIR`
- `VJEPA_IMG_SIZE`
- `VJEPA_VIDEO_FRAMES`
- `VJEPA_BATCH_SIZE`
- `ACCELERATOR` 기본값: `gpu`
- `USE_AMP=1`

완료 후 `metadata.json`이 생성되며, 여기의 `feature_dim`이 KD 학습 시의 `VJEPA_FEATURE_DIM`에 해당합니다. 다만 `VJEPA_FEATURE_DIM=0`이면 `.npy` 파일에서 자동 추론합니다.

## 4. 2-view 이미지 분류기
`front.png`, `top.png`만 사용하는 순수 이미지 경로입니다.

학습:

```bash
cd /workspace/stable_classification
bash full_train_twoview_image.sh
```

용도:

- teacher 없는 2-view baseline
- backbone/transform/fusion 비교 실험

## 5. 2-view KD 학습
`front/top` student가 비디오 teacher로부터 KD를 받는 핵심 경로입니다.

학습:

```bash
cd /workspace/stable_classification
bash full_train_twoview_kd.sh
```

이 경로는 학습 후 best checkpoint를 찾아 test inference까지 수행합니다.

현재 로컬 스크립트 기본값은 실험 편의상 일부 옵션이 켜져 있을 수 있습니다. 예를 들어 단일 실행 스크립트는 로컬 상태에 따라 `TEACHER_TYPE=vjepa`, `USE_FRONT_BACKBONE_FOR_TOP=1`, `INCLUDE_DEV_IN_TRAIN=1`처럼 설정되어 있을 수 있으므로, 재현 목적이면 실행 시 환경변수로 명시하는 편이 안전합니다.

출력:

- `runs/<exp>/checkpoints_twoview_kd/*.ckpt`
- `runs/<exp>/submission_twoview_kd.csv`

### 주요 옵션
teacher 관련:

- `TEACHER_CKPT`
- `TEACHER_TYPE={videomae,vjepa}`

student 관련:

- `FRONT_BACKBONE`
- `TOP_BACKBONE`
- `USE_FRONT_BACKBONE_FOR_TOP=1`
  - `TOP_BACKBONE`을 `FRONT_BACKBONE`과 동일하게 맞춤
- `PROJ_DIM`
- `DROPOUT`

KD / loss 관련:

- `KD_ALPHA`
- `KD_TEMPERATURE`
- `LABEL_SMOOTHING`
- `ENABLE_MOTION_MULTITASK`
- `AUX_MOTION_WEIGHT`
- `AUX_ONSET_WEIGHT`
- `AUX_SEVERITY_WEIGHT`

V-JEPA feature align 관련:

- `ENABLE_VJEPA_ALIGN`
- `EXTRACT_VJEPA_FEATURES`
- `VJEPA_FEATURE_DIR`
- `VJEPA_FEATURE_DIM`
- `VJEPA_WEIGHT`

### dev 절반을 train에 합치는 옵션
single-run 전용 옵션입니다.

- `INCLUDE_DEV_IN_TRAIN=1`
- `DEV_TRAIN_FRACTION=0.5`

동작:

- `dev`를 stratified split 해서 절반은 train에 추가
- 나머지 절반은 validation으로 유지
- `dev` 내부 class 비율을 유지

예시:

```bash
INCLUDE_DEV_IN_TRAIN=1 DEV_TRAIN_FRACTION=0.5 bash full_train_twoview_kd.sh
```

## 6. 2-view KD Cross-Validation + Ensemble
가장 많이 쓰는 제출 경로입니다.

학습:

```bash
cd /workspace/stable_classification
bash full_train_twoview_kd_cv.sh
```

핵심:

- `train + dev` 병합
- `source_split + label` 기준 `StratifiedKFold`
- fold별 best checkpoint 학습
- fold별 test 예측 평균
- `oof_predictions.csv` 생성
- 선택적으로 OOF 기반 postprocess 실행

기본 산출물:

- `fold_assignments.csv`
- `fold_summaries.json`
- `fold_metrics.csv`
- `oof_predictions.csv`
- `test_fold_predictions/fold_*.csv`
- `submission_twoview_kd_cv.csv`
- `run_summary.json`

### CV teacher 선택
- `TEACHER_TYPE={videomae,vjepa}`
- `TEACHER_CKPT=...`

예시:

```bash
TEACHER_TYPE=vjepa \
TEACHER_CKPT=/workspace/stable_classification/runs/vjepa_<exp>/checkpoints_vjepa/<best>.ckpt \
bash full_train_twoview_kd_cv.sh
```

### OOF postprocess
`OOF temperature scaling + ensemble weight search` 경로입니다.

기본적으로 [postprocess_oof_ensemble.py](/workspace/stable_classification/src/postprocess_oof_ensemble.py)를 호출합니다.

주요 옵션:

- `ENABLE_OOF_POSTPROCESS=1`
- `EXTRA_OOF_CSVS`
- `EXTRA_TEST_CSVS`
- `EXTRA_MODEL_NAMES`
- `POSTPROCESS_MAX_ITER`
- `POSTPROCESS_LR`

동작:

- 현재 run의 `oof_predictions.csv` + `submission_twoview_kd_cv.csv` 사용
- 추가 모델의 OOF/test CSV가 있으면 함께 weight search
- postprocessed submission 생성

추가 산출물:

- `submission_twoview_kd_cv_postprocessed.csv`
- `postprocess_report.json`

참고:

- 현재 로컬 스크립트 기본값은 실험 상태에 따라 `TEACHER_TYPE=vjepa`, `ENABLE_OOF_POSTPROCESS=1`처럼 설정돼 있을 수 있습니다.
- 이 README의 예시는 기능 설명 기준이며, 실제 실행 시에는 원하는 teacher / postprocess 설정을 명시적으로 넣는 편이 안전합니다.

## 자주 쓰는 실행 예시
### 1) V-JEPA teacher로 single-run KD
```bash
TEACHER_TYPE=vjepa \
TEACHER_CKPT=/workspace/stable_classification/runs/vjepa_<exp>/checkpoints_vjepa/<best>.ckpt \
ENABLE_VJEPA_ALIGN=1 \
bash full_train_twoview_kd.sh
```

### 2) V-JEPA teacher로 CV KD
```bash
TEACHER_TYPE=vjepa \
TEACHER_CKPT=/workspace/stable_classification/runs/vjepa_<exp>/checkpoints_vjepa/<best>.ckpt \
ENABLE_VJEPA_ALIGN=1 \
ENABLE_OOF_POSTPROCESS=1 \
bash full_train_twoview_kd_cv.sh
```

### 3) front/top 동일 backbone 사용
```bash
USE_FRONT_BACKBONE_FOR_TOP=1 bash full_train_twoview_kd.sh
```

### 4) dev 절반을 single-run train에 합치기
```bash
INCLUDE_DEV_IN_TRAIN=1 DEV_TRAIN_FRACTION=0.5 bash full_train_twoview_kd.sh
```

### 5) GPU 지정
```bash
DEVICE_IDS=0 DEVICES=1 bash full_train_twoview_kd_cv.sh
DEVICE_IDS=0,1 DEVICES=2 bash full_train_twoview_kd_cv.sh
```

## 로그 / 결과 위치
대부분의 학습 스크립트는 `runs/<experiment_name>` 아래에 결과를 저장합니다.

예:

- `runs/videomae_<timestamp>`
- `runs/vjepa_<timestamp>`
- `runs/twoview_kd_<timestamp>`
- `runs/twoview_kd_cv_<timestamp>`

TensorBoard 로그는 보통 각 실험의 `logs/` 아래에 저장됩니다.

## 참고
현재 루트 쉘 스크립트들은 실험 편의를 위해 로컬에서 자주 쓰는 기본값이 일부 바뀌어 있을 수 있습니다. 재현성 있게 사용하려면 실행 시 환경변수로 명시하는 쪽이 안전합니다.
