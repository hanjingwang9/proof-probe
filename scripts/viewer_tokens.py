"""Proof viewer, step 2 (GPU): per-token values for the demo attempts.

For each attempt in outputs/llama_viewer/demo_attempts.jsonl (from viewer_prep.py), one forward
pass over prompt + completion, as in activations.py, and for every attempt token:
- probe: h_t @ w + b at layer 15 (w, b from viewer_probe_L15.npz). These average exactly to the
  attempt's probe score, so the shading adds up to the real score.
- logprob: the model's log-probability of that token (the "model's confidence" baseline).
- the activation of each chosen Llama Scope SAE feature (viewer_meta.json), stored sparsely.
Also the attempt's mean residual (for a local check against the saved mean_L15 activations).

    python scripts/viewer_tokens.py configs/llama_main.yaml
Writes outputs/llama_viewer/{viewer_tokens.jsonl, viewer_check.npz}.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofprobe.io import load_config, read_jsonl, write_jsonl  # noqa: E402

D = Path("outputs") / "llama_viewer"


def token_values(model, tok, mcfg, attempts, w, b, layer, sae=None, features=()):
    """Per-token probe values, log-probs and SAE feature activations for each attempt."""
    import torch
    from tqdm import tqdm

    from proofprobe.activations import decoder_layers

    block = decoder_layers(model)[layer]
    dev = next(block.parameters()).device
    wt = torch.tensor(w, dtype=torch.float32, device=dev)
    feats = torch.tensor(list(features), dtype=torch.long, device=dev)
    captured = {}
    handle = block.register_forward_hook(lambda m, i, o: captured.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    rows, means = [], []
    try:
        for att in tqdm(attempts, desc="viewer tokens"):
            prompt_ids = tok(att["prompt"], add_special_tokens=not mcfg.get("chat", False))["input_ids"]
            attempt_ids = tok(att["completion"], add_special_tokens=False)["input_ids"]
            ids = torch.tensor([prompt_ids + attempt_ids], device=model.device)
            start, n = len(prompt_ids), len(attempt_ids)
            captured.clear()
            with torch.no_grad():
                out = model(ids, logits_to_keep=n + 1)
                h = captured["h"][0, start:].float()
                probe = (h @ wt + b).cpu().numpy()
                logits = out.logits[0, :-1]
                assert logits.shape[0] == n, (logits.shape, n)
                lp = torch.log_softmax(logits.float(), -1).gather(1, ids[0, start:].unsqueeze(1)).squeeze(1).cpu().numpy()
                fv = {}
                if sae is not None and len(feats):
                    acts = sae.encode(h)[:, feats].cpu().numpy()
                    for j, f in enumerate(features):
                        nz = np.nonzero(acts[:, j])[0]
                        if len(nz):
                            fv[str(f)] = [[int(t), round(float(acts[t, j]), 2)] for t in nz]
            means.append(h.mean(0).cpu().numpy())
            rows.append({"attempt_id": att["attempt_id"], "problem_id": att["problem_id"],
                         "tokens": tok.convert_ids_to_tokens(attempt_ids),
                         "probe": [round(float(x), 3) for x in probe],
                         "logprob": [round(float(x), 3) for x in lp], "sae": fv})
            del out
    finally:
        handle.remove()
    return rows, np.stack(means)


def main():
    from proofprobe.models import load_model
    from proofprobe.sae import load_sae

    cfg = load_config(sys.argv[1])
    mcfg = cfg["models"]["llama"]
    meta = json.loads((D / "viewer_meta.json").read_text())
    pz = np.load(D / f"viewer_probe_L{meta['layer']}.npz")
    attempts = read_jsonl(D / "demo_attempts.jsonl")
    features = [f["feature"] for f in meta["sae_features"]]
    model, tok = load_model(mcfg)
    sae = load_sae(mcfg["sae"], meta["layer"], next(model.parameters()).device)
    rows, means = token_values(model, tok, mcfg, attempts, pz["w"], float(pz["b"]), meta["layer"], sae, features)
    write_jsonl(D / "viewer_tokens.jsonl", rows)
    np.savez(D / "viewer_check.npz", attempt_ids=np.array([r["attempt_id"] for r in rows]), mean_h=means.astype(np.float32))
    print(f"wrote per-token values for {len(rows)} attempts, {sum(len(r['tokens']) for r in rows)} tokens")


if __name__ == "__main__":
    main()
