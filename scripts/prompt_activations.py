"""Direction 3 (GPU): activations on the prompt alone, before the model writes anything.

Can a probe on these predict whether the model will solve a problem? For each problem, one
forward pass over the exact prompt used for generation (taken from the attempts file), saving at
each configured layer:
- last_L{L}:     residual stream at the prompt's last token (where generation starts)
- meanall_L{L}:  mean over all prompt tokens
- meanprog_L{L}: mean over the tokens of this problem's program only. The instructions (and, for
  Llama, the worked example) are identical across problems, so this isolates the problem itself.
Layer numbering as in proofprobe/activations.py.

Resumable: progress is saved in small shards (outputs/<run>/<model>_prompt_acts/) and a rerun
skips finished problems, so a pre-empted job loses at most one shard.

    python scripts/prompt_activations.py configs/llama_main.yaml llama [--limit N]
Writes outputs/<run>/<model>_prompt_activations.npz (ids = problem ids) when all problems are done.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofprobe.checkpoint import ShardCheckpoint  # noqa: E402
from proofprobe.io import load_config, read_jsonl, run_dir  # noqa: E402


def problem_prompts(d, model):
    """{problem_id: prompt} from the attempts file, checking every attempt at a problem used the same prompt."""
    prompts = {}
    for a in read_jsonl(d / f"{model}_attempts.jsonl"):
        p = prompts.setdefault(a["problem_id"], a["prompt"])
        if p != a["prompt"]:
            raise RuntimeError(f"problem {a['problem_id']} has attempts with different prompts")
    return prompts


def program_span(prompt, program, offsets):
    """Token indices whose characters fall inside the problem's program (its last occurrence in the prompt)."""
    start = prompt.rfind(program)
    if start < 0:
        return None
    end = start + len(program)
    idx = [i for i, (a, b) in enumerate(offsets) if b > a and a >= start and b <= end]
    return idx or None


def main():
    import torch
    from tqdm import tqdm

    from proofprobe.activations import capture_layers
    from proofprobe.models import load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("model")
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems (for a test run)")
    ap.add_argument("--shard-size", type=int, default=25)
    args = ap.parse_args()

    cfg = load_config(args.config)
    mcfg = cfg["models"][args.model]
    d = run_dir(cfg)
    programs = {p["problem_id"]: p["hints_removed"] for p in read_jsonl(d / "problems.jsonl")}
    prompts = problem_prompts(d, args.model)
    order = [pid for pid in programs if pid in prompts]
    if args.limit:
        order = order[: args.limit]
    suffix = f"_limit{args.limit}" if args.limit else ""
    ckpt = ShardCheckpoint(d / f"{args.model}_prompt_acts{suffix}", shard_size=args.shard_size)
    todo = [pid for pid in order if pid not in ckpt.done]
    print(f"{len(order)} problems, {len(order) - len(todo)} already done, {len(todo)} to go")

    if todo:
        model, tok = load_model(mcfg)
        layers = mcfg["layers"]
        n_fallback = 0
        with capture_layers(model, layers) as captured:
            for pid in tqdm(todo, desc="prompt activations"):
                prompt = prompts[pid]
                # Same tokenization as generation and activations.py.
                enc = tok(prompt, add_special_tokens=not mcfg.get("chat", False), return_offsets_mapping=True)
                ids = torch.tensor([enc["input_ids"]], device=model.device)
                span = program_span(prompt, programs[pid].strip(), enc["offset_mapping"])
                if span is None:
                    n_fallback += 1
                    span = list(range(len(enc["input_ids"])))
                captured.clear()
                with torch.no_grad():
                    model(ids, logits_to_keep=1)
                if set(captured) != set(layers):
                    raise RuntimeError(f"hooks captured layers {sorted(captured)}, expected {layers}")
                row = {"n_prompt_tokens": len(enc["input_ids"]), "n_program_tokens": len(span)}
                for L in layers:
                    h = captured[L][0].float()
                    row[f"last_L{L}"] = h[-1].cpu().numpy().astype(np.float16)
                    row[f"meanall_L{L}"] = h.mean(0).cpu().numpy().astype(np.float16)
                    row[f"meanprog_L{L}"] = h[span].mean(0).cpu().numpy().astype(np.float16)
                captured.clear()
                ckpt.add(pid, row)
            ckpt.flush()
        if n_fallback:
            print(f"warning: program text not found in {n_fallback} prompts; meanprog = meanall for those")

    out = d / f"{args.model}_prompt_activations{suffix}.npz"
    ckpt.merge(out, order)
    print(f"saved prompt activations for {len(order)} problems to {out}")


if __name__ == "__main__":
    main()
