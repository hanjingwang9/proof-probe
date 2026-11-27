"""Proof viewer, step 1 (laptop): pick demo problems and train the probe used to shade tokens.

1. Out-of-fold probe scores (as in `report`: mean_L15, C=0.1, GroupKFold by problem) pick the
   demo problems:
   - "clear": mixed problems (>= 2 passing and >= 2 failing attempts) where the probe separates
     passing from failing best (highest within-problem AUROC; ties broken by more attempts).
   - "probe wrong": problems holding the most confidently wrong attempts: N_WRONG/2 with a failing
     attempt scored lowest (missed failures), N_WRONG/2 with a passing attempt scored highest (false alarms).
2. The probe is refit on every *other* problem, so no demo attempt was seen in training.
   Folded into one weight vector w and bias b (the scaler is absorbed), so for an attempt
   with per-token residuals h_t:  score = mean_t(h_t @ w) + b  =  mean_t(h_t @ w + b).
   The per-token value h_t @ w + b therefore averages exactly to the attempt's score.
3. Writes the demo attempts (prompt + completion) for the GPU job, and the SAE features to
   record per token (the 17 hand-labelled layer-15 features from question 3).

    python scripts/viewer_prep.py
Writes outputs/llama_viewer/{viewer_probe_L15.npz, demo_attempts.jsonl, viewer_meta.json}.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofprobe.io import read_jsonl, write_jsonl  # noqa: E402
from proofprobe.report import _auroc, _logreg, _out_of_fold, load_results  # noqa: E402

RUN, MODEL, LAYER, C = "llama_main", "llama", 15, 0.1
N_CLEAR, N_WRONG = 10, 8
d, out = Path("outputs") / RUN, Path("outputs") / "llama_viewer"
ver = {v["attempt_id"]: v for v in load_results(d, MODEL)[0] if v["status"] in ("verified", "failed")}
acts = np.load(d / f"{MODEL}_activations.npz")
idx = [i for i, a in enumerate(acts["attempt_ids"]) if a in ver]
ids = np.array([acts["attempt_ids"][i] for i in idx])
y = np.array([int(ver[a]["status"] == "failed") for a in ids])
g = np.array([ver[a]["problem_id"] for a in ids])
X = acts[f"mean_L{LAYER}"][idx].astype(np.float32)

# 1. pick demo problems from out-of-fold scores
oof = _out_of_fold(X, y, g, _logreg(C))
clear = []
for p in sorted(set(g)):
    m = g == p
    if y[m].sum() >= 2 and (1 - y[m]).sum() >= 2:
        clear.append((_auroc(y[m], oof[m]), m.sum(), p))
clear = [str(p) for _, _, p in sorted(clear, reverse=True)[:N_CLEAR]]
z = (oof - oof.mean()) / oof.std()
wrong, wrong_examples = [], []
for kind, order in [("missed failure", np.argsort(z)), ("false alarm", np.argsort(-z))]:
    want = 1 if kind == "missed failure" else 0  # missed: failing, lowest scores; false alarm: passing, highest
    n0 = len(wrong)
    for i in order:
        if y[i] != want or g[i] in clear or g[i] in wrong:
            continue
        wrong.append(str(g[i]))
        wrong_examples.append({"attempt_id": str(ids[i]), "kind": kind, "oof_score": round(float(oof[i]), 2)})
        if len(wrong) - n0 == N_WRONG // 2:
            break
demo = clear + wrong
is_demo = np.isin(g, demo)

# 2. refit on the other problems; fold the scaler into one weight vector
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sc = StandardScaler().fit(X[~is_demo])
clf = LogisticRegression(max_iter=2000, C=C).fit(sc.transform(X[~is_demo]), y[~is_demo])
w = (clf.coef_[0] / sc.scale_).astype(np.float64)
b = float(clf.intercept_[0] - (clf.coef_[0] * sc.mean_ / sc.scale_).sum())
check = clf.decision_function(sc.transform(X[is_demo]))
assert np.allclose(X[is_demo].astype(np.float64) @ w + b, check, atol=1e-3), "folded weights don't reproduce the probe"
demo_auroc = _auroc(y[is_demo], check)
clear_m = np.isin(g[is_demo], clear)
clear_auroc = _auroc(y[is_demo][clear_m], check[clear_m])

# 3. demo attempts and features for the GPU job
out.mkdir(parents=True, exist_ok=True)
np.savez(out / f"viewer_probe_L{LAYER}.npz", w=w.astype(np.float32), b=np.float32(b), layer=LAYER)
keep = set(ids[is_demo])
write_jsonl(out / "demo_attempts.jsonl", [{k: a[k] for k in ("attempt_id", "problem_id", "prompt", "completion")}
                                          for a in read_jsonl(d / f"{MODEL}_attempts.jsonl") if a["attempt_id"] in keep])
labels = json.loads((Path("..") / "project/results/2026-11-19_q3_feature_labels_L15.json").read_text())
ex = {str(f["feature"]): f for f in json.loads((d / f"{MODEL}_feature_examples_L{LAYER}.json").read_text())}
features = [{"feature": int(k), "label": v["desc"], "interp": v["interp"], "group": ex.get(k, {}).get("group")}
            for k, v in labels.items()]
meta = {"run": RUN, "layer": LAYER, "C": C, "clear_problems": clear, "probe_wrong_problems": wrong,
        "probe_wrong_examples": wrong_examples, "n_demo_attempts": int(is_demo.sum()),
        "n_train_attempts": int((~is_demo).sum()), "probe_auroc_on_demo_attempts": round(float(demo_auroc), 3),
        "probe_auroc_on_clear_problems": round(float(clear_auroc), 3),
        "sae_features": features}
(out / "viewer_meta.json").write_text(json.dumps(meta, indent=1))
print(f"clear: {clear}\nprobe wrong: {wrong}")
print(f"{is_demo.sum()} demo attempts ({y[is_demo].mean():.0%} failing), probe trained on {(~is_demo).sum()}; "
      f"AUROC on demo attempts {demo_auroc:.3f} (clear problems {clear_auroc:.3f}); {len(keep)} attempts written; {len(features)} SAE features")
for e in wrong_examples:
    print("  wrong:", e)
