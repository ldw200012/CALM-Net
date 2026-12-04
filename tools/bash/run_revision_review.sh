#!/usr/bin/env bash
# Launch all major-revision review experiments into runs_review/.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p runs_review/logs results

DATE_SUFFIX="$(date +%Y%m%d)"
LOG_FILE="runs_review/logs/orchestrator_${DATE_SUFFIX}.log"

echo "Starting revision review experiments at $(date)" | tee -a "${LOG_FILE}"
echo "Logs: runs_review/logs/" | tee -a "${LOG_FILE}"

nohup python3 tools/run_revision_review.py \
  --task all \
  --models dgcnn,calmnet,pointtransformer \
  --seeds 0,1,2,3,4 \
  --gpus 0,1,2,3 \
  --ablation-models mpfan_norm_geo,mpfan_posenc,mpfan_dualreid \
  --ablation-seed 0 \
  --date-suffix "${DATE_SUFFIX}" \
  >> "${LOG_FILE}" 2>&1 &

echo "Orchestrator PID: $!" | tee -a "${LOG_FILE}"
echo "Monitor with: tail -f ${LOG_FILE}"
