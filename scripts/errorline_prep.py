"""Error-line check, step 1 (laptop): does the probe's per-token signal sit on the line Dafny flags?

Writes the inputs for the GPU job (scripts/errorline_tokens.py):
- errorline_probes.npz: one probe per fold of the main result's GroupKFold(5) split (mean_L15,
  C=0.1), with the scaler folded in (w, b), so an attempt's per-token values h_t @ w + b average
  to its out-of-fold score. Each attempt is scored by the probe that never saw its problem.
- errorline_attempts.jsonl: every failing attempt whose Dafny output has at least one error
  location, with its fold.

    python scripts/errorline_prep.py
Writes outputs/llama_errorline/.
"""
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofprobe.io import read_jsonl, write_jsonl  # noqa: E402
from proofprobe.report import _logreg, _out_of_fold, load_results  # noqa: E402

RUN, MODEL, LAYER, C = "llama_main", "llama", 15, 0.1
d, out = Path("outputs") / RUN, Path("outputs") / "llama_errorline"
ERR = re.compile(r"attempt\.dfy\((\d+),(\d+)\): Error")

ver = {v["attempt_id"]: v for v in load_results(d, MODEL)[0] if v["status"] in ("verified", "failed")}
acts = np.load(d / f"{MODEL}_activations.npz")
idx = [i for i, a in enumerate(acts["attempt_ids"]) if a in ver]
ids = [str(acts["attempt_ids"][i]) for i in idx]
y = np.array([int(ver[a]["status"] == "failed") for a in ids])
g = np.array([ver[a]["problem_id"] for a in ids])
X = acts[f"mean_L{LAYER}"][idx].astype(np.float32)

W, B, fold = [], [], np.full(len(y), -1)
for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(X, y, g)):  # same split as report._out_of_fold
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(max_iter=2000, C=C).fit(sc.transform(X[tr]), y[tr])
    W.append(clf.coef_[0] / sc.scale_)
    B.append(clf.intercept_[0] - (clf.coef_[0] * sc.mean_ / sc.scale_).sum())
    fold[te] = k
W, B = np.array(W), np.array(B)
folded = np.einsum("ij,ij->i", X.astype(np.float64), W[fold]) + B[fold]
oof = _out_of_fold(X, y, g, _logreg(C))
assert np.allclose(folded, oof, atol=1e-3), "per-fold probes don't reproduce the out-of-fold scores"

raw = {r["attempt_id"]: r for r in read_jsonl(d / f"{MODEL}_verified.jsonl")}
attempts = {a["attempt_id"]: a for a in read_jsonl(d / f"{MODEL}_attempts.jsonl")}
rows = []
for a, f, yy in zip(ids, fold, y):
    if yy == 1 and ERR.search(raw[a]["dafny_output"]):
        at = attempts[a]
        rows.append({"attempt_id": a, "problem_id": at["problem_id"], "fold": int(f),
                     "prompt": at["prompt"], "completion": at["completion"]})
out.mkdir(parents=True, exist_ok=True)
np.savez(out / f"errorline_probes_L{LAYER}.npz", W=W.astype(np.float32), B=B.astype(np.float32), layer=LAYER)
write_jsonl(out / "errorline_attempts.jsonl", rows)
print(f"{len(rows)} failing attempts with an error location (of {y.sum()} failing); "
      f"{len(set(r['problem_id'] for r in rows))} problems; folds {np.bincount([r['fold'] for r in rows]).tolist()}")
