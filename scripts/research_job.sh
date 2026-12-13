#!/bin/bash
# GPU: follow-up experiments (prompt-only activations, the model's own confidence).
# Every step is resumable, so rerunning this script after a pre-emption continues where it stopped.
#
# Usage: bash scripts/research_job.sh <config> <model> <steps> [min_gpu_gb] [limit]
#   steps: comma-separated from prompt, ptrue, verbal
#   bash scripts/research_job.sh configs/qwen_main.yaml qwen prompt,ptrue,verbal 75
#   bash scripts/research_job.sh configs/llama_main.yaml llama prompt,ptrue 15 5   # 5-item test run
set -euo pipefail
CONFIG=$1; MODEL=$2; STEPS=$3; MIN_GPU_GB=${4:-0}; LIMIT=${5:-}
if [ -f "${VENV:-.venv}/bin/activate" ]; then source "${VENV:-.venv}/bin/activate"; fi
export PYTHONUNBUFFERED=1
LIM=(); if [ -n "$LIMIT" ]; then LIM=(--limit "$LIMIT"); fi

echo "research job: config=$CONFIG model=$MODEL steps=$STEPS limit=${LIMIT:-none} on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
gpu_gb=$(python -c "import torch; print(torch.cuda.get_device_properties(0).total_memory // 2**30)")
echo "usable GPU memory (first GPU): ${gpu_gb} GB"
if (( gpu_gb < MIN_GPU_GB )); then echo "GPU has ${gpu_gb} GB, need ${MIN_GPU_GB} GB; exiting"; exit 1; fi

if [[ ",$STEPS," == *",prompt,"* ]]; then
  python scripts/prompt_activations.py "$CONFIG" "$MODEL" "${LIM[@]}"
fi
METHODS=$(echo "$STEPS" | tr ',' '\n' | grep -E '^(ptrue|verbal)$' | paste -sd, - || true)
if [ -n "$METHODS" ]; then
  python scripts/self_confidence.py "$CONFIG" "$MODEL" --methods "$METHODS" "${LIM[@]}"
fi
echo "finished $(date)"
