"""Direction 2 (no GPU): the probe vs. asking the model whether its proof will verify.

Scores compared on the report's evaluation set (verified/failed attempts from `load_results`):
- probe: out-of-fold probe (as in the report: L2 logistic regression, C=0.1, layer from nested CV)
- P(True): model's probability of "Yes" to "Will Dafny verify this program?" (scripts/self_confidence.py)
- verbalized: model's stated 0-100 probability (chat models only)
- token confidence: mean token log-probability of the attempt (the report's baseline)
- probe + P(True): second-level logistic regression on [probe score, P(True) log-odds], itself
  cross-validated by problem, to see whether the two carry different information.
For each: AUROC across and within problem (bootstrap CIs over problems), the paired difference
probe minus that score, and the pass rate when it selects one of k=5 attempts.

    python scripts/selfconf_analysis.py llama_main llama mean_L15
    python scripts/selfconf_analysis.py qwen_main qwen mean_L48
Writes outputs/<run>/<model>_selfconf_analysis.json.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from proofprobe.io import read_jsonl  # noqa: E402
from proofprobe.report import (_logreg, _out_of_fold, _score_summary, diff_summary,  # noqa: E402
                               load_results, paired_auroc_diff)
from selection_analysis import expected_pass  # noqa: E402

K = 5


def main():
    run, model, feature = sys.argv[1], sys.argv[2], sys.argv[3]
    d = Path("outputs") / run
    ver = {v["attempt_id"]: v for v in load_results(d, model)[0] if v["status"] in ("verified", "failed")}
    acts = np.load(d / f"{model}_activations.npz")
    idx = [i for i, a in enumerate(acts["attempt_ids"]) if a in ver]
    ids = [str(acts["attempt_ids"][i]) for i in idx]
    y = np.array([int(ver[a]["status"] == "failed") for a in ids])
    g = np.array([ver[a]["problem_id"] for a in ids])

    # Every score is oriented so that higher = more likely to fail.
    scores = {"probe": _out_of_fold(acts[feature][idx].astype(np.float32), y, g, _logreg(0.1))}
    pt = {r["attempt_id"]: r for r in read_jsonl(d / f"{model}_selfconf_ptrue.jsonl")}
    missing = [a for a in ids if a not in pt]
    if missing:
        raise RuntimeError(f"{len(missing)} evaluation attempts have no P(True) row, e.g. {missing[:3]}")
    p_true = np.clip(np.array([pt[a]["p_true"] for a in ids]), 1e-6, 1 - 1e-6)
    scores["P(True)"] = -p_true
    verbal_path = d / f"{model}_selfconf_verbal.jsonl"
    if verbal_path.exists():
        vb = {r["attempt_id"]: r["percent"] for r in read_jsonl(verbal_path)}
        scores["verbalized"] = -np.array([np.nan if vb.get(a) is None else vb[a] for a in ids], dtype=float)
    lp = {r["attempt_id"]: r["mean_logprob"] for r in read_jsonl(d / f"{model}_logprobs.jsonl")}
    scores["token confidence"] = -np.array([lp[a] for a in ids])
    stacked = np.column_stack([scores["probe"], np.log(p_true / (1 - p_true))]).astype(np.float32)
    scores["probe + P(True)"] = _out_of_fold(stacked, y, g, _logreg(1.0))

    out = {"run": run, "model": model, "feature": feature, "n_attempts": len(ids),
           "mean_p_true_passing": round(float(p_true[y == 0].mean()), 4),
           "mean_p_true_failing": round(float(p_true[y == 1].mean()), 4), "methods": {}}
    by_problem = defaultdict(list)
    for i in range(len(ids)):
        by_problem[g[i]].append(i)
    for name, s in scores.items():
        ok = ~np.isnan(s)
        r = {"n": int(ok.sum()), **_score_summary(y[ok], s[ok], g[ok])}
        if name != "probe" and ok.all():
            diffs = paired_auroc_diff(y, scores["probe"], s, g)
            r["probe_minus_this"] = {"across": diff_summary(diffs["across"]), "within": diff_summary(diffs["within"])}
            r["corr_with_probe"] = round(float(np.corrcoef(scores["probe"], s)[0, 1]), 3)
        if ok.all():
            # Selection: submit the attempt this score rates least likely to fail, among a random k-subset.
            sel = [expected_pass([1 - y[i] for i in sorted(rows, key=lambda i: s[i])], K)
                   for rows in by_problem.values() if len(rows) >= K]
            r[f"selection_pass_rate_k{K}"] = round(float(np.mean(sel)), 4)
        out["methods"][name] = r
    rand = [np.mean([1 - y[i] for i in rows]) for rows in by_problem.values() if len(rows) >= K]
    out[f"random_pass_rate_k{K}"] = round(float(np.mean(rand)), 4)

    (d / f"{model}_selfconf_analysis.json").write_text(json.dumps(out, indent=1))
    print(f"{model}: {len(ids)} attempts; mean P(True) on passing {out['mean_p_true_passing']:.3f} vs failing "
          f"{out['mean_p_true_failing']:.3f}; random pick at k={K}: {out[f'random_pass_rate_k{K}']:.3f}")
    for name, r in out["methods"].items():
        line = (f"  {name:17s} across {r['auroc']:.3f} {r['ci_95']}  within {r['within_problem_auroc']:.3f} "
                f"{r['within_problem_ci_95']}")
        if f"selection_pass_rate_k{K}" in r:
            line += f"  pick@{K} {r[f'selection_pass_rate_k{K}']:.3f}"
        if "probe_minus_this" in r:
            a, w = r["probe_minus_this"]["across"], r["probe_minus_this"]["within"]
            line += f"  | probe-this {a['mean']:+.3f} {a['ci_95']} / {w['mean']:+.3f} {w['ci_95']}"
        print(line)


if __name__ == "__main__":
    main()
