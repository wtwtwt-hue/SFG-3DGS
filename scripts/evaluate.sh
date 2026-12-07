#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 2 ]; then
  echo "Usage: bash scripts/evaluate.sh SCENE_PATH MODEL_PATH [additional resolution arguments]" >&2
  exit 1
fi

SCENE_PATH="$1"
MODEL_PATH="$2"
shift 2

python render.py \
  -s "${SCENE_PATH}" \
  -m "${MODEL_PATH}" \
  --eval \
  --skip_train \
  "$@"

python metrics.py -m "${MODEL_PATH}"
