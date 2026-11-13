"""Loading a model and building its prompt from the config."""
from . import prompts


def load_model(mcfg):
    import torch
    import transformers
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(mcfg["hf_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # needed for batched generation

    # Most models load as AutoModelForCausalLM. Qwen3.8-27B is saved as a multimodal
    # model, and its weights only line up with that class (we use only its text side).
    auto_class = getattr(transformers, mcfg.get("auto_class", "AutoModelForCausalLM"))
    model, info = auto_class.from_pretrained(
        mcfg["hf_id"],
        dtype=getattr(torch, mcfg.get("dtype", "bfloat16")),
        device_map="auto",
        output_loading_info=True,
    )
    # A name mismatch between checkpoint and model leaves weights randomly initialized
    # with only a warning. Fail loudly instead.
    if info["missing_keys"]:
        raise RuntimeError(f"{len(info['missing_keys'])} weights missing from checkpoint, e.g. {sorted(info['missing_keys'])[:3]}")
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
