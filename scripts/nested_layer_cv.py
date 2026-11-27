"""Question 1 without a hand-picked layer: nested cross-validation over layer and pooling.

The layer (and mean vs. last-token pooling) was chosen by hand: Llama's on pilot data, Qwen's
in advance. Picking the best of several candidates and reporting its score is optimistic. Here
the choice is made inside each training split instead:

- outer loop: 5 folds by problem (as in `report`). For each outer fold:
- inner loop: 5 folds by problem over the outer-training problems only. Every candidate feature
  (mean_L*, last_L*) gets inner out-of-fold scores; the winner is the one with the highest
  average of inner across-problem and within-problem AUROC (we report both, so we select on both).
- the winner is refit on all outer-training problems and scores the outer-test problems.

The assembled outer scores are summarized as in `report` (AUROC across problems and within
problem, with problem-level bootstrap CIs). This is an unbiased estimate of "probe with the
layer chosen from data", to compare with the hand-picked layer.

    python scripts/nested_layer_cv.py llama_main llama
Writes outputs/<run>/<model>_nested_layer_cv.json.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proofprobe.report import _auroc, _logreg, _out_of_fold, _per_problem_aurocs, _score_summary, load_results  # noqa: E402

run, model = sys.argv[1], sys.argv[2]
d = Path("outputs") / run
ver = {v["attempt_id"]: v for v in load_results(d, model)[0] if v["status"] in ("verified", "failed")}
acts = np.load(d / f"{model}_activations.npz")
idx = [i for i, a in enumerate(acts["attempt_ids"]) if a in ver]
ids = [acts["attempt_ids"][i] for i in idx]
y = np.array([int(ver[a]["status"] == "failed") for a in ids])
g = np.array([ver[a]["problem_id"] for a in ids])
cands = sorted(k for k in acts.files if k.startswith(("mean_L", "last_L")))
X = {k: acts[k][idx].astype(np.float32) for k in cands}
fit = _logreg(0.1)


def inner_metric(s, yy, gg):
    a = _auroc(yy, s)
    w = _per_problem_aurocs(yy, s, gg)
    return (a + np.mean(list(w.values()))) / 2 if w else a


score = np.full(len(y), np.nan)
chosen = []
for k_out, (tr, te) in enumerate(GroupKFold(n_splits=5).split(y, y, g)):
    inner = {c: inner_metric(_out_of_fold(X[c][tr], y[tr], g[tr], fit), y[tr], g[tr]) for c in cands}
    best = max(inner, key=inner.get)
    chosen.append({"fold": k_out, "chosen": best, "inner": {c: round(float(v), 3) for c, v in inner.items()}})
    score[te] = fit(X[best][tr], y[tr], X[best][te])
    print(f"fold {k_out}: chose {best}  " + "  ".join(f"{c} {v:.3f}" for c, v in inner.items()), flush=True)

out = {"run": run, "model": model, "candidates": cands, "selection": "mean of inner across- and within-problem AUROC",
       "nested": _score_summary(y, score, g), "folds": chosen, "times_chosen": dict(Counter(c["chosen"] for c in chosen)),
       "fixed_feature_for_comparison": {c: _score_summary(y, _out_of_fold(X[c], y, g, fit), g) for c in cands}}
(d / f"{model}_nested_layer_cv.json").write_text(json.dumps(out, indent=1))
n = out["nested"]
print(f"nested (layer chosen inside each training split): across {n['auroc']:.3f} {n['ci_95']}, "
      f"within {n['within_problem_auroc']:.3f} {n['within_problem_ci_95']}; chosen {out['times_chosen']}")
for c, v in out["fixed_feature_for_comparison"].items():
    print(f"  fixed {c:9} across {v['auroc']:.3f}  within {v['within_problem_auroc']:.3f}")
