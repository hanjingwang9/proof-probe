"""Paired comparison: activation probe vs. a text-only baseline, on the same attempts.

Both classifiers get out-of-fold scores (cross-validation by problem). Then we
bootstrap over problems and look at the *difference* in AUROC on each resample,
which is a fairer test than checking whether two separate intervals overlap.

Usage: python scripts/compare_probe_text.py <run> [model] [feature]
  e.g. python scripts/compare_probe_text.py llama_v2 llama mean_L15
"""
import sys

import numpy as np

from proofprobe.io import read_jsonl
from proofprobe.report import _auroc, _logreg, _out_of_fold, _per_problem_aurocs, text_features

run = sys.argv[1]
model = sys.argv[2] if len(sys.argv) > 2 else "llama"
feature = sys.argv[3] if len(sys.argv) > 3 else "mean_L15"
d = f"outputs/{run}"

trivial = {b["problem_id"] for b in read_jsonl(f"{d}/problem_baseline.jsonl") if b["verifies_without_hints"]}
ver = {v["attempt_id"]: v for v in read_jsonl(f"{d}/{model}_verified.jsonl") if v["problem_id"] not in trivial}
acts = np.load(f"{d}/{model}_activations.npz")
idx = [i for i, a in enumerate(acts["attempt_ids"]) if a in ver and ver[a]["status"] in ("verified", "failed")]
rows = [ver[acts["attempt_ids"][i]] for i in idx]
y = np.array([int(r["status"] == "failed") for r in rows])
g = np.array([r["problem_id"] for r in rows])

programs = {a["attempt_id"]: a["program"] for a in read_jsonl(f"{d}/{model}_attempts.jsonl")}
originals = {p["problem_id"]: p["hints_removed"] for p in read_jsonl(f"{d}/problems.jsonl")}
lp = {s["attempt_id"]: s for s in read_jsonl(f"{d}/{model}_logprobs.jsonl")}
F = np.array(
    [text_features(originals[r["problem_id"]], programs[r["attempt_id"]], lp[r["attempt_id"]]["n_tokens"])[0] for r in rows],
    dtype=np.float32,
)
X = acts[feature][idx].astype(np.float32)

s_probe = _out_of_fold(X, y, g, _logreg(0.1))
s_text = _out_of_fold(F, y, g, _logreg(1.0))

rng = np.random.default_rng(0)
uniq = np.unique(g)
ix = {k: np.flatnonzero(g == k) for k in uniq}
per_probe, per_text = _per_problem_aurocs(y, s_probe, g), _per_problem_aurocs(y, s_text, g)
mixed = np.array(sorted(per_probe))
diff_across, diff_within = [], []
for _ in range(2000):
    take = np.concatenate([ix[k] for k in rng.choice(uniq, len(uniq))])
    a, b = _auroc(y[take], s_probe[take]), _auroc(y[take], s_text[take])
    if a is not None:
        diff_across.append(a - b)
    diff_within.append(np.mean([per_probe[k] - per_text[k] for k in rng.choice(mixed, len(mixed))]))


def show(name, diffs):
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    print(f"  {name}: {diffs.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]  (share of resamples with diff <= 0: {np.mean(diffs <= 0):.3f})")


print(f"{run} / {model} / {feature}: {len(y)} attempts, {int((y == 0).sum())} verified, {len(mixed)} problems with both")
print(f"  probe AUROC {_auroc(y, s_probe):.2f} | text baseline AUROC {_auroc(y, s_text):.2f} | score correlation {np.corrcoef(s_probe, s_text)[0, 1]:.2f}")
show("probe - text, across problems", diff_across)
show("probe - text, within problem ", diff_within)
