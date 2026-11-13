#!/bin/bash
# Download model weights into the Hugging Face cache ($HF_HOME if set).
# Usage: scripts/download_models.sh meta-llama/Llama-3.1-8B [Qwen/Qwen3.8-27B ...]
# Gated models (Llama) need a Hugging Face token: `hf auth login`, or HF_TOKEN set.
set -euo pipefail
for repo in "$@"; do
  # Only the weights, config and tokenizer files (skips duplicate formats like original/*.pth).
  # One pattern per --include flag: listing several after one flag silently skipped "*.json".
  hf download "$repo" --include "*.json" --include "*.safetensors" --include "*.jinja" \
    --include "tokenizer*" --include "*.txt"
done
