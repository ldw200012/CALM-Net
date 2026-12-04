#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES=3
set -euo pipefail

# Task A (synthetic ray-casting corners) and Task B (range-stratified test-set
# analysis). Both run on the host conda env (open3d + pandas + matplotlib) and
# are CPU-bound; the GPU pin is enforced anyway so that any CUDA work stays on
# physical GPU 3, which the process sees as cuda:0.

cd "$(dirname "$0")/../.."

echo "== device check (must report exactly one visible device) =="
python -c "import torch; print(torch.cuda.current_device(), torch.cuda.get_device_name(0))"
nvidia-smi -i 3 --query-gpu=index,uuid,memory.used,memory.total --format=csv

echo "== Task A: synthetic corner ray-casting =="
python scripts/synthetic_corner/run_experiment.py "$@"
python scripts/synthetic_corner/plot_results.py

echo "== Task B: range-stratified real-data analysis =="
python scripts/range_analysis/extract_metadata.py
python scripts/range_analysis/build_curves.py
python scripts/range_analysis/accuracy_by_bin.py

echo "== done; GPU logs =="
tail -n 12 results/synthetic_corner/gpu_log.txt results/range_analysis/gpu_log.txt
nvidia-smi -i 3 --query-gpu=index,memory.used --format=csv
