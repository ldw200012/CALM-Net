#!/usr/bin/env bash
# test_reid.sh
#
# Usage:
#   ./test_reid.sh <GPU_ID> <model_name> <checkpoint_name> <data_name> [load_dims] [val_subsample_mode]
#
# Example:
#   ./test_reid.sh 0 pointnet epoch_120 reid_nuscenes_pts 6 fps
#
# The script sets the GPU, then launches torchpack-distributed
# evaluation with the chosen model config and checkpoint.

set -euo pipefail

# ---- Parse arguments --------------------------------------------------------
if [[ $# -lt 4 || $# -gt 6 ]]; then
  echo "Usage: $0 <GPU_ID> <model_name> <checkpoint_name> <data_name> [load_dims] [val_subsample_mode]"
  exit 1
fi

GPU_ID="$1"
MODEL_NAME="$2"
CKPT_NAME="$3"
DATA_NAME="$4"
LOAD_DIMS="${5:-6}"
VAL_SUBSAMPLE_MODE="${6:-fps}"

echo "Load dims: ${LOAD_DIMS}, val subsample mode: ${VAL_SUBSAMPLE_MODE}"

# ---- Launch evaluation ------------------------------------------------------
CUDA_VISIBLE_DEVICES="${GPU_ID}" \
MASTER_ADDR=localhost \
torchpack dist-run -v -np 1 \
  python tools/train.py \
  "configs_reid/${DATA_NAME}/testing/testing_${MODEL_NAME}.py" \
  --checkpoint "${CKPT_NAME}" \
  --load-dims "${LOAD_DIMS}" \
  --val-subsample-mode "${VAL_SUBSAMPLE_MODE}"

# ./test_reid.sh 0 pointnet epoch_120 reid_nuscenes_pts 6 fps