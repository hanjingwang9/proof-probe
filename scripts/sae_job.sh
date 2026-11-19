#!/bin/bash
# GPU: SAE features for every unique attempt (questions 2-3). Run after generation.
# Usage: bash scripts/sae_job.sh <model> <config>     e.g. bash scripts/sae_job.sh llama configs/llama_main.yaml
# Needs the SAE weights in the Hugging Face cache first (scripts/download_saes.sh).
# Fits on one 20 GB GPU (Llama-3.1-8B plus three bfloat16 SAEs, ~17.6 GB).
set -euo pipefail
if [ -f "${VENV:-.venv}/bin/activate" ]; then source "${VENV:-.venv}/bin/activate"; fi
export PYTHONUNBUFFERED=1
echo "sae: model=$1 config=$2 on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m proofprobe.pilot sae --config "$2" --model "$1"
echo "finished $(date)"
