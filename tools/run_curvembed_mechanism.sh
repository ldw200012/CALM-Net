#!/usr/bin/env bash
set -euo pipefail
cd /mpfan
export PYTHONUNBUFFERED=1
# GPU selection: default to 1 (free); overridable, e.g. ANALYSIS_GPU=2 bash ...
export ANALYSIS_GPU="${ANALYSIS_GPU:-1}"
mkdir -p results/curvembed_mechanism
exec python -u tools/analyze_curvembed_mechanism.py \
  --batch-size 128 \
  --tsne-pairs 3000 \
  --models DGCNN,CALM-Net \
  > results/curvembed_mechanism/run_full.log 2>&1
