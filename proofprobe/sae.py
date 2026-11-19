"""Llama Scope sparse autoencoders (He et al. 2024) and per-attempt SAE features.

Llama Scope releases one SAE per layer, trained on the residual stream after decoder
block L of Llama-3.1-8B base ("L{L}R"). That is the same point our probes read
(see activations.py). Each SAE folder has `hyperparams.json` and
`checkpoints/final.safetensors` with encoder/decoder weights and biases.

Encoding, following the release's hyperparameters (checked for L15R-8x):
- "dataset-wise" input normalization: x is scaled by sqrt(d_model) / avg_norm, where
  avg_norm is the dataset's average activation norm (`dataset_average_activation_norm.in`)
- pre = encoder(x_scaled)       (decoder bias is *not* subtracted first)
- JumpReLU: keep pre where pre * ||decoder column|| > threshold * input_scale, else 0
  (`sparsity_include_decoder_norm: true` means the threshold applies to the
  decoder-norm-scaled value). The extra `input_scale` factor follows SAELens's Llama
  Scope loader. Without it, ~190 features fired per token on our data (L15); with it,
  ~38, in line with the k=50 these SAEs were trained with. (Checked Nov 17 on saved
  last-token activations; see the project worklog.)

Because it's easy to get one of these details wrong, `encode` is checked on real
activations every run: we report the fraction of variance the SAE fails to explain
(FVU, against the mean over all attempt tokens), the relative error ||x - x_hat||^2 /
||x||^2, the cosine between x and x_hat, and the average number of active features per
token (L0). Expect L0 of tens of features; our code tokens are unlike the SAE's
training text, so reconstruction will be somewhat worse than the paper's numbers.

For each attempt and SAE feature we keep (over the attempt's tokens):
- mean activation, max activation, the token position of the max, and the fraction
  of tokens where the feature is active
stored sparsely (only features active somewhere in the attempt).
"""
import json

import numpy as np
from tqdm import tqdm


class LlamaScopeSAE:
    def __init__(self, weights, hparams, device, dtype=None):
        import torch

        # Weights stay in bfloat16 by default (as released): three float32 SAEs plus the
        # model would not fit on a 20 GB GPU. Thresholding and summaries happen in float32.
        self.dtype = dtype or torch.bfloat16

        self.d_model = hparams["d_model"]
        self.threshold = float(hparams["jump_relu_threshold"])
        if hparams.get("norm_activation") == "dataset-wise":
            self.scale = self.d_model**0.5 / hparams["dataset_average_activation_norm"]["in"]
        else:
            self.scale = 1.0
        if hparams.get("apply_decoder_bias_to_pre_encoder"):
            raise NotImplementedError("this SAE subtracts the decoder bias before encoding; not supported")
        self.include_decoder_norm = bool(hparams.get("sparsity_include_decoder_norm", False))

        w = lambda k: weights[k].to(device=device, dtype=self.dtype)
        self.W_enc = w("encoder.weight")  # (d_sae, d_model)
        self.b_enc = weights["encoder.bias"].to(device=device, dtype=torch.float32)  # (d_sae,)
        self.W_dec = w("decoder.weight")  # (d_model, d_sae)
        self.b_dec = weights["decoder.bias"].to(device=device, dtype=torch.float32)  # (d_model,)
        self.dec_norm = self.W_dec.float().norm(dim=0)  # (d_sae,)
        self.d_sae = self.W_enc.shape[0]

    def encode(self, x):
        """x: (tokens, d_model) residual stream in model units. Returns (tokens, d_sae)."""
        pre = ((x.float() * self.scale).to(self.dtype) @ self.W_enc.T).float() + self.b_enc
        gate = pre * self.dec_norm if self.include_decoder_norm else pre
        return pre * (gate > self.threshold * self.scale)

    def decode(self, acts):
        """Back to model units (undoes the input scaling)."""
        return ((acts.to(self.dtype) @ self.W_dec.T).float() + self.b_dec) / self.scale


def load_sae(scfg, layer, device):
    """Download (or read from the HF cache) the SAE for one layer."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    folder = scfg["folder"].format(layer=layer)
    hp = json.load(open(hf_hub_download(scfg["repo"], f"{folder}/hyperparams.json")))
    expected = f"blocks.{layer}.hook_resid_post"
    if hp["hook_point_in"] != expected:
        raise RuntimeError(f"SAE {folder} reads {hp['hook_point_in']}, expected {expected}")
    weights = load_file(hf_hub_download(scfg["repo"], f"{folder}/checkpoints/final.safetensors"))
    return LlamaScopeSAE(weights, hp, device)


def summarize_tokens(acts):
    """Per-feature summary of one attempt's SAE activations (tokens x d_sae, torch).

    Returns numpy arrays for the features active on at least one token:
    feature index, mean over tokens, max, position of the max, fraction of tokens active.
    """
    active = acts > 0
    any_active = active.any(0)
    idx = any_active.nonzero().squeeze(1)
    sub = acts[:, idx]
    mx, arg = sub.max(0)
    return (
        idx.cpu().numpy().astype(np.int32),
        sub.mean(0).cpu().numpy().astype(np.float16),
        mx.cpu().numpy().astype(np.float16),
        arg.cpu().numpy().astype(np.int32),
        active[:, idx].float().mean(0).cpu().numpy().astype(np.float16),
    )


def record_sae(model, tok, mcfg, attempts):
    """Run the model on each attempt and store SAE feature summaries at each SAE layer.

    Returns ({layer: arrays for np.savez}, token rows, check stats).
    """
    import torch

    from .activations import decoder_layers

    scfg = mcfg["sae"]
    layers = scfg["layers"]
    blocks = decoder_layers(model)
    # Put each SAE on the same GPU as its layer (matters only if the model is split across GPUs).
    saes = {L: load_sae(scfg, L, next(blocks[L].parameters()).device) for L in layers}

    parts = {L: {"feature": [], "mean": [], "max": [], "argmax": [], "frac": [], "count": []} for L in layers}
    # For the reconstruction check (sums over all attempt tokens)
    check = {L: {"sq_err": 0.0, "sq_norm": 0.0, "sum_x": 0.0, "cos_sum": 0.0, "l0_sum": 0.0, "tokens": 0} for L in layers}
    token_rows = []
    captured = {}

    def hook(L):
        def fn(module, inputs, output):
            captured[L] = output[0] if isinstance(output, tuple) else output
        return fn

    handles = [blocks[L].register_forward_hook(hook(L)) for L in layers]
    try:
        for att in tqdm(attempts, desc="sae"):
            prompt_ids = tok(att["prompt"], add_special_tokens=not mcfg.get("chat", False))["input_ids"]
            attempt_ids = tok(att["completion"], add_special_tokens=False)["input_ids"]
            ids = torch.tensor([prompt_ids + attempt_ids], device=model.device)
            start = len(prompt_ids)

            captured.clear()
            with torch.no_grad():
                model(ids, logits_to_keep=1)  # we only need the hooks, not the logits
                for L in layers:
                    h = captured[L][0, start:].float()
                    sae = saes[L]
                    acts = sae.encode(h)
                    # Check: reconstruction error vs. the variance of the tokens around their mean.
                    recon = sae.decode(acts)
                    c = check[L]
                    c["sq_err"] += float(((recon - h) ** 2).sum())
                    c["sq_norm"] += float((h**2).sum())
                    c["sum_x"] = c["sum_x"] + h.sum(0).double()
                    c["cos_sum"] += float(torch.nn.functional.cosine_similarity(recon, h, dim=1).sum())
                    c["l0_sum"] += float((acts > 0).sum())
                    c["tokens"] += acts.shape[0]

                    f, mean, mx, arg, frac = summarize_tokens(acts)
                    p = parts[L]
                    p["feature"].append(f)
                    p["mean"].append(mean)
                    p["max"].append(mx)
                    p["argmax"].append(arg)
                    p["frac"].append(frac)
                    p["count"].append(len(f))
            captured.clear()
            token_rows.append({"attempt_id": att["attempt_id"], "tokens": tok.convert_ids_to_tokens(attempt_ids)})
    finally:
        for h in handles:
            h.remove()

    out = {}
    for L in layers:
        p = parts[L]
        out[L] = {
            "attempt_ids": np.array([a["attempt_id"] for a in attempts]),
            "indptr": np.concatenate([[0], np.cumsum(p["count"])]).astype(np.int64),
            "feature": np.concatenate(p["feature"]),
            "mean": np.concatenate(p["mean"]),
            "max": np.concatenate(p["max"]),
            "argmax": np.concatenate(p["argmax"]),
            "frac": np.concatenate(p["frac"]),
            "d_sae": np.array(saes[L].d_sae),
        }
    stats = {}
    for L, c in check.items():
        n = c["tokens"]
        if not n:
            continue
        centered = c["sq_norm"] - float((c["sum_x"] ** 2).sum()) / n  # total squared deviation from the mean
        stats[f"L{L}"] = {
            "fvu": round(c["sq_err"] / centered, 4),
            "relative_error": round(c["sq_err"] / c["sq_norm"], 4),
            "mean_cosine": round(c["cos_sum"] / n, 4),
            "mean_l0": round(c["l0_sum"] / n, 1),
            "tokens": n,
            "decoder_norm_mean": round(float(saes[L].dec_norm.mean()), 4),
        }
    return out, token_rows, stats


def load_feature_matrix(path, stat="mean", attempt_ids=None):
    """Read a saved SAE file as a scipy CSR matrix (attempts x features) for one statistic.

    If attempt_ids is given, rows follow that order (every id must be present).
    """
    from scipy.sparse import csr_matrix

    z = np.load(path)
    m = csr_matrix((z[stat].astype(np.float32), z["feature"], z["indptr"]), shape=(len(z["attempt_ids"]), int(z["d_sae"])))
    ids = list(z["attempt_ids"])
    if attempt_ids is not None:
        pos = {a: i for i, a in enumerate(ids)}
        m = m[[pos[a] for a in attempt_ids]]
        ids = list(attempt_ids)
    return m, ids
