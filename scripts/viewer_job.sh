#!/bin/bash
# GPU: per-token probe values, log-probs and SAE features for the proof viewer's demo attempts.
# Run scripts/viewer_prep.py first (laptop). Usage: bash scripts/viewer_job.sh configs/llama_main.yaml
set -euo pipefail
if [ -f "${VENV:-.venv}/bin/activate" ]; then source "${VENV:-.venv}/bin/activate"; fi
export PYTHONUNBUFFERED=1
echo "viewer: config=$1 on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/viewer_tokens.py "$1"
echo "finished $(date)"
