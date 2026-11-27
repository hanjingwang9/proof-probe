"""One steering direction per failure type, for the follow-up steering experiment.

Same split as the main steering run (the 65 training problems in llama_steer/steer_split.json;
steering is tested on the other 57). For each failure type R, the direction is the mean over
training problems of mean(failed with R) - mean(failed without R), on mean-pooled activations
at one layer: what distinguishes *this kind* of failure from other failures at the same problem.

We contrast with other failures, not with passing attempts, because "failed with R minus passed"
is mostly the generic "wrong proof" direction (cosine 0.96 with it for postcondition failures).

Also reports, per direction: its cosine with the generic direction, and how well it separates
attempts failing with R from other failures within the held-out problems.

    python scripts/make_reason_vectors.py llama_main llama 15 llama_steer llama_steer_reasons
Writes outputs/<out>/reason_vector_<R>_L<layer>.npy, problems.jsonl (the held-out half), reason_vectors.json.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofprobe.report import load_results  # noqa: E402

REASONS = ["postcondition", "invariant_on_entry", "invariant_not_maintained", "index_out_of_range"]
src, model, layer, steer_run, dst = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
d, sdir, out = Path("outputs") / src, Path("outputs") / steer_run, Path("outputs") / dst
split = json.loads((sdir / "steer_split.json").read_text())
rows = {r["attempt_id"]: r for r in load_results(d, model)[0] if r["status"] in ("verified", "failed")}
acts = np.load(d / f"{model}_activations.npz")
X = acts[f"mean_L{layer}"].astype(np.float32)
pos = {a: i for i, a in enumerate(acts["attempt_ids"]) if a in rows}
by = {}
for a in pos:
    by.setdefault(rows[a]["problem_id"], []).append(rows[a])
generic = np.load(sdir / f"wrong_proof_vector_L{layer}.npy")
generic /= np.linalg.norm(generic)


def split_fails(p, reason):
    f = [r for r in by.get(p, []) if r["status"] == "failed"]
    return [r for r in f if reason in r["reasons"]], [r for r in f if reason not in r["reasons"]]


def mean(rs):
    return X[[pos[r["attempt_id"]] for r in rs]].mean(0)


out.mkdir(parents=True, exist_ok=True)
info = {"source_run": src, "layer": layer, "split_from": steer_run, "reasons": {}}
for reason in REASONS:
    diffs = [mean(w) - mean(o) for p in split["train_problems"] for w, o in [split_fails(p, reason)] if w and o]
    v = np.mean(diffs, axis=0)
    u = v / np.linalg.norm(v)
    held = []
    for p in split["test_problems"]:
        w, o = split_fails(p, reason)
        if w and o:
            held.append(np.mean([X[pos[a["attempt_id"]]] @ u > X[pos[b["attempt_id"]]] @ u for a in w for b in o]))
    np.save(out / f"reason_vector_{reason}_L{layer}.npy", v)
    info["reasons"][reason] = {"n_train_problems": len(diffs), "norm": float(np.linalg.norm(v)),
                               "cos_with_generic": round(float(u @ generic), 3),
                               "heldout_within_auroc_vs_other_failures": round(float(np.mean(held)), 3),
                               "n_test_problems": len(held)}
    print(reason, info["reasons"][reason])
U = np.array([np.load(out / f"reason_vector_{r}_L{layer}.npy") for r in REASONS])
U /= np.linalg.norm(U, axis=1, keepdims=True)
info["cosines_between_reasons"] = {f"{a}|{b}": round(float(U[i] @ U[j]), 3)
                                   for i, a in enumerate(REASONS) for j, b in enumerate(REASONS) if i < j}
print(info["cosines_between_reasons"])
shutil.copy(sdir / "problems.jsonl", out / "problems.jsonl")
shutil.copy(sdir / f"wrong_proof_vector_L{layer}.npy", out / f"wrong_proof_vector_L{layer}.npy")
(out / "reason_vectors.json").write_text(json.dumps(info, indent=1))
