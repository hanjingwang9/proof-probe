"""Check that a model loads the way the pipeline expects, without loading weights.

Builds the model on PyTorch's "meta" device (shapes only, no memory), so it runs
in seconds on a login node. Reports which class AutoModelForCausalLM picks and how
many decoder layers it has, which should match `layers` in the config.

Usage: python scripts/check_model.py Qwen/Qwen3.8-27B
"""
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM

repo = sys.argv[1]
cfg = AutoConfig.from_pretrained(repo)
print("config class:", type(cfg).__name__, "| model_type:", cfg.model_type)

with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(cfg)
print("AutoModelForCausalLM ->", type(model).__name__)

text_cfg = cfg.get_text_config()
print("num_hidden_layers:", text_cfg.num_hidden_layers, "| hidden_size:", text_cfg.hidden_size)
n_params = sum(p.numel() for p in model.parameters())
print(f"parameters: {n_params / 1e9:.1f}B")
