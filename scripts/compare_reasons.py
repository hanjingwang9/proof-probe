"""Question 2, paired: for each failure reason, activation probe vs. bag-of-words text baseline.

Among failed attempts, one-vs-rest per reason (same setup as `report`). Both classifiers get
out-of-fold scores (cross-validation by problem); then a paired bootstrap over problems
gives the AUROC difference across problems and within problem, as in compare_probe_text.py.

Usage: python scripts/compare_reasons.py <run> <model> <feature>
  e.g. python scripts/compare_reasons.py llama_main llama mean_L15
Writes outputs/<run>/<model>_reasons_paired.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proofprobe.io import read_jsonl  # noqa: E402
from proofprobe.report import (  # noqa: E402
    _auroc,
    _logreg,
    _out_of_fold,
    _per_problem_aurocs,
    bag_of_words,
    load_results,
    reasons_to_test,
    text_features,
)

run, model, feature = sys.argv[1], sys.argv[2], sys.argv[3]
d = Path("outputs") / run
ver = {v["attempt_id"]: v for v in load_results(d, model)[0]}
acts = np.load(d / f"{model}_activations.npz")
idx = [i for i, a in enumerate(acts["attempt_ids"]) if a in ver and ver[a]["status"] == "failed"]
rows = [ver[acts["attempt_ids"][i]] for i in idx]
g = np.array([r["problem_id"] for r in rows])
reasons = [r["reasons"] for r in rows]
X = acts[feature][idx].astype(np.float32)
programs = {a["attempt_id"]: a["program"] for a in read_jsonl(d / f"{model}_attempts.jsonl")}
originals = {p["problem_id"]: p["hints_removed"] for p in read_jsonl(d / "problems.jsonl")}
T = np.array([text_features(originals[r["problem_id"]], programs[r["attempt_id"]], 0)[1] for r in rows], dtype=object)


def paired(y, s1, s2, rng, n_boot=2000):
    uniq = np.unique(g)
    ix = {k: np.flatnonzero(g == k) for k in uniq}
    p1, p2 = _per_problem_aurocs(y, s1, g), _per_problem_aurocs(y, s2, g)
    mixed = np.array(sorted(p1))
    across, within = [], []
    for _ in range(n_boot):
        take = np.concatenate([ix[k] for k in rng.choice(uniq, len(uniq))])
        a, b = _auroc(y[take], s1[take]), _auroc(y[take], s2[take])
        if a is not None and b is not None:
            across.append(a - b)
        if len(mixed):
            within.append(np.mean([p1[k] - p2[k] for k in rng.choice(mixed, len(mixed))]))

    def summ(x):
        x = np.array(x)
        return {"diff": round(float(x.mean()), 3), "ci_95": [round(float(v), 3) for v in np.percentile(x, [2.5, 97.5])],
                "share_le_0": round(float(np.mean(x <= 0)), 3)} if len(x) else None

    return {
        "probe_auroc": round(float(_auroc(y, s1)), 3), "bow_auroc": round(float(_auroc(y, s2)), 3),
        "probe_within": round(float(np.mean(list(p1.values()))), 3) if p1 else None,
        "bow_within": round(float(np.mean(list(p2.values()))), 3) if p2 else None,
        "n_problems_within": int(len(mixed)), "across": summ(across), "within": summ(within),
    }


rng = np.random.default_rng(0)
out = {"run": run, "model": model, "feature": feature, "n_failed": len(rows), "reasons": {}}
print(f"{run} / {model} / {feature}: {len(rows)} failed attempts")
for reason in reasons_to_test(reasons, g):
    y = np.array([int(reason in rs) for rs in reasons])
    s_probe = _out_of_fold(X, y, g, _logreg(0.1))
    s_bow = _out_of_fold(T, y, g, bag_of_words)
    res = paired(y, s_probe, s_bow, rng)
    res["n_with_reason"] = int(y.sum())
    out["reasons"][reason] = res
    a, w = res["across"], res["within"]
    print(f"  {reason:25} n={res['n_with_reason']:5} probe {res['probe_auroc']:.2f}/{res['probe_within']:.2f} "
          f"bow {res['bow_auroc']:.2f}/{res['bow_within']:.2f} | across {a['diff']:+.2f} {a['ci_95']} "
          f"| within {w['diff']:+.2f} {w['ci_95']} ({res['n_problems_within']} problems)")
(d / f"{model}_reasons_paired.json").write_text(json.dumps(out, indent=1))
