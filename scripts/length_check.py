"""Does attempt length explain the probe? Probe score with length regressed out.

The probe's out-of-fold score (as in `report`) is regressed on log(attempt tokens), across
all attempts (a line with an intercept), and the residual is scored like the original.
Within problem, length can only matter through attempts of the same problem differing in
length, so we also report length alone as a predictor. The original probe score is kept.

    python scripts/length_check.py llama_main llama mean_L15
Writes outputs/<run>/<model>_length_check_<feature>.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proofprobe.io import read_jsonl  # noqa: E402
from proofprobe.report import _logreg, _out_of_fold, _score_summary, load_results  # noqa: E402

run, model, feature = sys.argv[1], sys.argv[2], sys.argv[3]
d = Path("outputs") / run
ver = {v["attempt_id"]: v for v in load_results(d, model)[0] if v["status"] in ("verified", "failed")}
n_tok = {r["attempt_id"]: r["n_tokens"] for r in read_jsonl(d / f"{model}_logprobs.jsonl")}
acts = np.load(d / f"{model}_activations.npz")
idx = [i for i, a in enumerate(acts["attempt_ids"]) if a in ver]
ids = [acts["attempt_ids"][i] for i in idx]
y = np.array([int(ver[a]["status"] == "failed") for a in ids])
g = np.array([ver[a]["problem_id"] for a in ids])
X = acts[feature][idx].astype(np.float32)
loglen = np.log(np.array([n_tok[a] for a in ids], dtype=float))

score = _out_of_fold(X, y, g, _logreg(0.1))
A = np.column_stack([np.ones_like(loglen), loglen])
resid = score - A @ np.linalg.lstsq(A, score, rcond=None)[0]
out = {
    "run": run, "model": model, "feature": feature, "n": len(y),
    "corr_probe_score_vs_log_length": round(float(np.corrcoef(score, loglen)[0, 1]), 3),
    "probe": _score_summary(y, score, g),
    "probe_length_regressed_out": _score_summary(y, resid, g),
    "length_alone": _score_summary(y, loglen, g),
}
(d / f"{model}_length_check_{feature}.json").write_text(json.dumps(out, indent=1))
for k in ["probe", "probe_length_regressed_out", "length_alone"]:
    v = out[k]
    print(f"{k:28} across {v['auroc']:.3f} {v['ci_95']}  within {v['within_problem_auroc']:.3f} {v['within_problem_ci_95']}")
print("corr(probe score, log length):", out["corr_probe_score_vs_log_length"])
