"""Record each attempt's activations and token log-probabilities.

We re-run the model on (prompt + completion) in a single forward pass rather than
hooking into generation. The completion is the model's own text up to the end of
the program (for chat models this includes anything it wrote before the code). For every attempt we save, at each configured layer:

- the residual stream at the last token of the attempt
- the mean residual stream over the attempt's tokens

plus the attempt's token log-probabilities, which give the "model's own
confidence" baseline for question 1.

Layer numbering: `hidden_states[0]` is the embedding output and
`hidden_states[l]` is the residual stream after block l-1. So config layer L
(Llama Scope's "L{L}R", the residual stream after block L) is hidden_states[L + 1].

TODO (for the proof viewer): also save per-token activations at one layer.
"""
import numpy as np
from tqdm import tqdm


def record(model, tok, mcfg, attempts):
    import torch

    layers = mcfg["layers"]
    last = {L: [] for L in layers}
    mean = {L: [] for L in layers}
    logprob_stats = []

    for att in tqdm(attempts, desc="activations"):
        prompt_ids = tok(att["prompt"], add_special_tokens=not mcfg.get("chat", False))["input_ids"]
        attempt_ids = tok(att["completion"], add_special_tokens=False)["input_ids"]
        ids = torch.tensor([prompt_ids + attempt_ids], device=model.device)
        start = len(prompt_ids)

        with torch.no_grad():
            out = model(ids, output_hidden_states=True)

        for L in layers:
            h = out.hidden_states[L + 1][0, start:].float()
            last[L].append(h[-1].cpu().numpy())
            mean[L].append(h.mean(0).cpu().numpy())

        # Log-prob of each attempt token given everything before it.
        logits = out.logits[0, start - 1 : -1].float()
        lp = torch.log_softmax(logits, dim=-1)
        token_lp = lp.gather(1, ids[0, start:].unsqueeze(1)).squeeze(1).cpu().numpy()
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
