#!/bin/bash
# GPU half of the pilot: generate attempts, then record activations.
# Dafny verification and the report run separately (they don't need a GPU).
#
# Usage: bash scripts/gpu_job.sh <model> <config> [min_gpu_gb]
#   bash scripts/gpu_job.sh llama configs/pilot_tiny.yaml
#   bash scripts/gpu_job.sh qwen configs/qwen_v2.yaml 75       # one 80 GB GPU
#   bash scripts/gpu_job.sh qwen configs/qwen_v2_2gpu.yaml 38  # two 40-48 GB GPUs (model is split across them)
# Optional environment variables: VENV (default .venv), HF_HOME, HF_HUB_OFFLINE.
# Generation resumes from the last finished problem if the run is interrupted and restarted.

set -euo pipefail
MODEL=$1
CONFIG=$2
MIN_GPU_GB=${3:-0}   # optional: exit early if the GPU is smaller than this (e.g. 75 for Qwen on one GPU)

if [ -f "${VENV:-.venv}/bin/activate" ]; then source "${VENV:-.venv}/bin/activate"; fi
export PYTHONUNBUFFERED=1

echo "model=$MODEL config=$CONFIG on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
# Ask PyTorch, not nvidia-smi: on a partitioned (MIG) GPU nvidia-smi reports the whole card
# (it said 40 GB on a 20 GB slice), while PyTorch sees the slice's real size.
gpu_gb=$(python -c "import torch; print(torch.cuda.get_device_properties(0).total_memory // 2**30)")
echo "usable GPU memory (first GPU): ${gpu_gb} GB"
if (( gpu_gb < MIN_GPU_GB )); then
  echo "GPU has ${gpu_gb} GB, need ${MIN_GPU_GB} GB; exiting"
  exit 1
fi

python -m proofprobe.pilot generate    --config "$CONFIG" --model "$MODEL"
python -m proofprobe.pilot activations --config "$CONFIG" --model "$MODEL"

echo "finished $(date)"
