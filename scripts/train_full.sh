#!/usr/bin/env bash
set -euo pipefail

SCENE_NAME="${1:-truck}"
GPU_ID="${2:-0}"
MIPNERF_ROOT="${MIPNERF_ROOT:-data/mipnerf}"
TANDT_ROOT="${TANDT_ROOT:-data/tandt_db/tandt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-output/full}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONUNBUFFERED=1

EXTRA_ARR=()
case "${SCENE_NAME}" in
  truck|train)
    SCENE_PATH="${TANDT_ROOT}/${SCENE_NAME}"
    ;;
  bonsai|counter|kitchen|room)
    SCENE_PATH="${MIPNERF_ROOT}/${SCENE_NAME}"
    EXTRA_ARR=(-r 2)
    ;;
  bicycle|flowers|garden|stump|treehill)
    SCENE_PATH="${MIPNERF_ROOT}/${SCENE_NAME}"
    EXTRA_ARR=(-r 4)
    ;;
  *)
    echo "Unknown scene: ${SCENE_NAME}" >&2
    exit 1
    ;;
esac

if [ ! -d "${SCENE_PATH}" ]; then
  echo "Scene directory does not exist: ${SCENE_PATH}" >&2
  exit 1
fi

MODEL_PATH="${OUTPUT_ROOT}/${SCENE_NAME}"
mkdir -p "${MODEL_PATH}"

python train.py \
  -s "${SCENE_PATH}" \
  -m "${MODEL_PATH}" \
  --eval \
  --iterations 30000 \
  --use_saliency_regrowth \
  --use_edge_weight \
  --use_depth_loss \
  --use_low_freq_sh_reg \
  --regrowth_weight 0.4 \
  --depth_edge_threshold 0.18 \
  --depth_start_iter 3000 \
  --depth_weight 0.001 \
  --sh_reg_start_iter 20000 \
  --lambda_sh_reg 1e-5 \
  --sh_saliency_thresh 0.2 \
  --sh_scale_ratio 0.02 \
  --sh_grad_decay 0.3 \
  "${EXTRA_ARR[@]}"

echo "Training completed: ${MODEL_PATH}"
