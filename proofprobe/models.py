"""Loading a model and building its prompt from the config."""
from . import prompts


def load_model(mcfg):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(mcfg["hf_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # needed for batched generation
    model = AutoModelForCausalLM.from_pretrained(
        mcfg["hf_id"],
        torch_dtype=getattr(torch, mcfg.get("dtype", "bfloat16")),
        device_map="auto",
    )
    model.eval()
    return model, tok


def build_prompt(mcfg, tok, program):
    """The exact prompt text fed to the model (reused when recording activations)."""
    if not mcfg.get("chat", False):
        return prompts.completion_prompt(program)
    return tok.apply_chat_template(
        prompts.chat_messages(program),
        tokenize=False,
        add_generation_prompt=True,
        **mcfg.get("chat_template_kwargs", {}),
    )
