#!/bin/bash
# GPU: per-token probe values for every failing attempt (error-line check). Run scripts/errorline_prep.py first.
# Usage: bash scripts/errorline_job.sh configs/llama_main.yaml
set -euo pipefail
if [ -f "${VENV:-.venv}/bin/activate" ]; then source "${VENV:-.venv}/bin/activate"; fi
export PYTHONUNBUFFERED=1
echo "errorline: config=$1 on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/errorline_tokens.py "$1"
echo "finished $(date)"
