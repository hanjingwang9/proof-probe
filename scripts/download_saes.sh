#!/bin/bash
# Download the Llama Scope SAEs for the given layers (default 8 15 23), ~540 MB each.
# Usage: scripts/download_saes.sh [layer ...]
set -euo pipefail
REPO=OpenMOSS-Team/Llama3_1-8B-Base-LXR-8x
layers=("${@:-8 15 23}")
args=()
for L in ${layers[@]}; do
  args+=(--include "Llama3_1-8B-Base-L${L}R-8x/hyperparams.json" --include "Llama3_1-8B-Base-L${L}R-8x/checkpoints/final.safetensors")
done
hf download "$REPO" "${args[@]}"
