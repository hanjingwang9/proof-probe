#!/bin/bash
# GPU: steering experiment (sample attempts under each steering condition).
# Usage: bash scripts/steer_job.sh <model> <config>   e.g. bash scripts/steer_job.sh llama configs/llama_steer.yaml
# Needs outputs/<run>/problems.jsonl and the vector file (scripts/make_steer_vector.py).
# Resumes from the last finished (condition, problem) if restarted.
set -euo pipefail
if [ -f "${VENV:-.venv}/bin/activate" ]; then source "${VENV:-.venv}/bin/activate"; fi
export PYTHONUNBUFFERED=1
echo "steer: model=$1 config=$2 on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m proofprobe.pilot steer --config "$2" --model "$1"
echo "finished $(date)"
