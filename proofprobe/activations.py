"""Record each attempt's activations and token log-probabilities.

We re-run the model on (prompt + completion) in a single forward pass rather than
hooking into generation. The completion is the model's own text up to the end of
the program (for chat models this includes anything it wrote before the code).
For every attempt we save, at each configured layer:

- the residual stream at the last token of the attempt
- the mean residual stream over the attempt's tokens

plus the attempt's token log-probabilities, which give the "model's own
confidence" baseline for question 1.

Layer numbering: config layer L is the residual stream after decoder block L
(0-indexed), i.e. Llama Scope's "L{L}R", or `hidden_states[L + 1]` in Hugging Face
terms. We read it with forward hooks on just those blocks instead of
output_hidden_states, which would keep every layer in GPU memory.

TODO (for the proof viewer): also save per-token activations at one layer.
"""
from contextlib import contextmanager

import numpy as np
from tqdm import tqdm


def decoder_layers(model):
    """The model's list of decoder blocks (found by length, so it works for Llama and Qwen)."""
    import torch

    n = model.config.get_text_config().num_hidden_layers
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) == n and name.endswith("layers"):
            return module
    raise RuntimeError(f"couldn't find a ModuleList of {n} decoder layers")


@contextmanager
def capture_layers(model, layers):
    """Forward hooks on the given decoder blocks; yields a dict filled with {layer: block output} on each forward pass."""
    blocks = decoder_layers(model)
    captured = {}

    def hook(L):
        def fn(module, inputs, output):
            captured[L] = output[0] if isinstance(output, tuple) else output
        return fn

    handles = [blocks[L].register_forward_hook(hook(L)) for L in layers]
    try:
        yield captured
    finally:
        for h in handles:
            h.remove()


def record(model, tok, mcfg, attempts):
    import torch

    layers = mcfg["layers"]
    last = {L: [] for L in layers}
    mean = {L: [] for L in layers}
    logprob_stats = []

    with capture_layers(model, layers) as captured:
        for att in tqdm(attempts, desc="activations"):
            prompt_ids = tok(att["prompt"], add_special_tokens=not mcfg.get("chat", False))["input_ids"]
            attempt_ids = tok(att["completion"], add_special_tokens=False)["input_ids"]
            ids = torch.tensor([prompt_ids + attempt_ids], device=model.device)
            start = len(prompt_ids)
            n_att = len(attempt_ids)

            captured.clear()
            with torch.no_grad():
                # Only the logits that predict attempt tokens (positions start-1 .. end-2).
                # Full-sequence logits (seq x vocab) ran a 20 GB GPU out of memory.
                out = model(ids, logits_to_keep=n_att + 1)
            if set(captured) != set(layers):
                raise RuntimeError(f"hooks captured layers {sorted(captured)}, expected {layers}")

            for L in layers:
                h = captured[L][0, start:].float()
                last[L].append(h[-1].cpu().numpy())
                mean[L].append(h.mean(0).cpu().numpy())

            # Log-prob of each attempt token given everything before it. Done in chunks so
            # the float32 copy of (tokens x vocab) stays small.
            logits = out.logits[0, :-1]
            targets = ids[0, start:]
            if logits.shape[0] != n_att:
                raise RuntimeError(f"expected {n_att} logit rows, got {logits.shape[0]} (logits_to_keep ignored?)")
            chunks = []
            for i in range(0, n_att, 256):
                lp = torch.log_softmax(logits[i : i + 256].float(), dim=-1)
                chunks.append(lp.gather(1, targets[i : i + 256].unsqueeze(1)).squeeze(1))
            token_lp = torch.cat(chunks).cpu().numpy()
            del out, logits
            captured.clear()
            logprob_stats.append(
                {
                    "attempt_id": att["attempt_id"],
                    "mean_logprob": float(token_lp.mean()),
                    "min_logprob": float(token_lp.min()),
                    "n_tokens": int(len(token_lp)),
                }
            )

    arrays = {}
    for L in layers:
        arrays[f"last_L{L}"] = np.stack(last[L]).astype(np.float16)
        arrays[f"mean_L{L}"] = np.stack(mean[L]).astype(np.float16)
    return arrays, logprob_stats
