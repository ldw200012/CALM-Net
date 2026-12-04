#!/usr/bin/env bash
# train_reid.sh
#
# Usage:
#   ./train_reid.sh <GPU_ID> <model_name> <data_name> [load_dims] [val_subsample_mode]
#
# Example:
#   ./train_reid.sh 0 pointnet reid_nuscenes_pts 6 fps
#
# The script sets the selected GPU, then launches torchpack-distributed
# training with the chosen model-specific config.

set -euo pipefail

# ---- Parse arguments --------------------------------------------------------
if [[ $# -lt 3 || $# -gt 5 ]]; then
  echo "Usage: $0 <GPU_ID> <model_name> <data_name> [load_dims] [val_subsample_mode]"
  exit 1
fi

GPU_ID="$1"
MODEL_NAME="$2"
DATA_NAME="$3"
LOAD_DIMS="${4:-6}"
VAL_SUBSAMPLE_MODE="${5:-fps}"

TIMESTAMP="$(date +%y%m%d_%H%M%S)"
RUN_DIR="runs/${TIMESTAMP}_${MODEL_NAME}"

echo "Run directory: ${RUN_DIR}"
echo "Load dims: ${LOAD_DIMS}, val subsample mode: ${VAL_SUBSAMPLE_MODE}"

# ---- Launch training --------------------------------------------------------
CUDA_VISIBLE_DEVICES="${GPU_ID}" \
MASTER_ADDR=localhost \
torchpack dist-run -v -np 1 \
  python tools/train.py \
  "configs_reid/${DATA_NAME}/training/training_${MODEL_NAME}.py" \
  --seed 33 \
  --run-dir "${RUN_DIR}" \
  --load-dims "${LOAD_DIMS}" \
  --val-subsample-mode "${VAL_SUBSAMPLE_MODE}"

# ./train_reid.sh 0 pointnet reid_nuscenes_pts 6 fps
# --seed 66 \
# --seed 42 \
# --seed 33 \
# --seed 11 \
# --seed 22 \
