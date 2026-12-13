"""Direction 1 (no GPU): can the probe pick which attempt to submit?

Setting: the model samples k attempts at a problem; a selector submits one of them to Dafny.
Selectors:
- random:     any one of the k (= the model's plain pass rate)
- probe:      the attempt with the lowest out-of-fold probe score (least likely to fail)
- confidence: the attempt with the highest mean token log-probability
- oracle:     a passing attempt whenever one of the k passes (the ceiling)
Expected pass rates are exact over all k-subsets of each problem's attempts (no sampling):
if attempts are sorted best-first by the selector, the one at rank r (0-indexed) is chosen from a
random k-subset with probability C(n-1-r, k-1) / C(n, k).

Also: verifier calls needed to find the first passing attempt when attempts are checked in
selector order, for problems with at least one pass (random order: (n+1)/(passes+1) in expectation).

Probe scores are the report's: out-of-fold (5 folds by problem) L2 logistic regression, C=0.1, on
the layer nested cross-validation picked. Intervals: 95% bootstrap over problems.

    python scripts/selection_analysis.py llama_main llama mean_L15
    python scripts/selection_analysis.py qwen_main qwen mean_L48
Writes outputs/<run>/<model>_selection.json.
"""
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofprobe.io import read_jsonl  # noqa: E402
from proofprobe.report import _logreg, _out_of_fold, load_results  # noqa: E402


def expected_pass(passes_sorted, k):
    """Expected pass rate of submitting the best-ranked of a random k-subset (passes sorted best-first)."""
    n = len(passes_sorted)
    return sum(comb(n - 1 - r, k - 1) * p for r, p in enumerate(passes_sorted)) / comb(n, k)


def oracle_pass(passes, k):
    n, f = len(passes), len(passes) - sum(passes)
    return 1 - comb(f, k) / comb(n, k)


def calls_to_first_pass(passes_sorted):
    return passes_sorted.index(1) + 1


def bootstrap(per_problem, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(per_problem, dtype=float)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def main():
    run, model, feature = sys.argv[1], sys.argv[2], sys.argv[3]
    d = Path("outputs") / run
    ver = {v["attempt_id"]: v for v in load_results(d, model)[0] if v["status"] in ("verified", "failed")}
    acts = np.load(d / f"{model}_activations.npz")
    idx = [i for i, a in enumerate(acts["attempt_ids"]) if a in ver]
    ids = [str(acts["attempt_ids"][i]) for i in idx]
    y = np.array([int(ver[a]["status"] == "failed") for a in ids])
    g = np.array([ver[a]["problem_id"] for a in ids])
    probe = _out_of_fold(acts[feature][idx].astype(np.float32), y, g, _logreg(0.1))
    lp = {s["attempt_id"]: s["mean_logprob"] for s in read_jsonl(d / f"{model}_logprobs.jsonl")}
    conf = np.array([lp[a] for a in ids])

    by_problem = defaultdict(list)
    for i, a in enumerate(ids):
        by_problem[str(g[i])].append((int(1 - y[i]), float(probe[i]), float(conf[i])))

    def ranked(rows, key, reverse=False):
        return [r[0] for r in sorted(rows, key=key, reverse=reverse)]

    out = {"run": run, "model": model, "feature": feature, "n_attempts": len(ids), "n_problems": len(by_problem),
           "n_problems_with_a_pass": sum(any(r[0] for r in rows) for rows in by_problem.values()),
           "n_problems_mixed": sum(0 < sum(r[0] for r in rows) < len(rows) for rows in by_problem.values()),
           "by_k": {}, "calls_to_first_pass": {}}
    max_k = max(len(rows) for rows in by_problem.values())
    for k in range(1, max_k + 1):
        probs = {p: rows for p, rows in by_problem.items() if len(rows) >= k}
        per = defaultdict(list)
        for rows in probs.values():
            passes = [r[0] for r in rows]
            per["random"].append(np.mean(passes))
            per["probe"].append(expected_pass(ranked(rows, lambda r: r[1]), k))
            per["confidence"].append(expected_pass(ranked(rows, lambda r: r[2], reverse=True), k))
            per["oracle"].append(oracle_pass(passes, k))
        diff = np.array(per["probe"]) - np.array(per["random"])
        diff_c = np.array(per["probe"]) - np.array(per["confidence"])
        out["by_k"][k] = {
            "n_problems": len(probs),
            **{m: round(float(np.mean(v)), 4) for m, v in per.items()},
            "probe_minus_random": round(float(diff.mean()), 4), "probe_minus_random_ci": bootstrap(diff),
            "probe_minus_confidence": round(float(diff_c.mean()), 4), "probe_minus_confidence_ci": bootstrap(diff_c),
        }

    calls = defaultdict(list)
    for rows in by_problem.values():
        passes = [r[0] for r in rows]
        if not any(passes):
            continue
        calls["random"].append((len(rows) + 1) / (sum(passes) + 1))
        calls["probe"].append(calls_to_first_pass(ranked(rows, lambda r: r[1])))
        calls["confidence"].append(calls_to_first_pass(ranked(rows, lambda r: r[2], reverse=True)))
    saved = np.array(calls["random"]) - np.array(calls["probe"])
    out["calls_to_first_pass"] = {
        "n_problems": len(calls["random"]),
        **{m: round(float(np.mean(v)), 3) for m, v in calls.items()},
        "random_minus_probe": round(float(saved.mean()), 3), "random_minus_probe_ci": bootstrap(saved),
    }

    (d / f"{model}_selection.json").write_text(json.dumps(out, indent=1))
    print(f"{model} ({feature}): {out['n_attempts']} attempts, {out['n_problems']} problems, "
          f"{out['n_problems_with_a_pass']} with a pass, {out['n_problems_mixed']} mixed")
    print(f"{'k':>3} {'n':>4} {'random':>7} {'conf':>7} {'probe':>7} {'oracle':>7}   probe-random [95% CI]")
    for k, r in out["by_k"].items():
        print(f"{k:>3} {r['n_problems']:>4} {r['random']:>7.3f} {r['confidence']:>7.3f} {r['probe']:>7.3f} {r['oracle']:>7.3f}"
              f"   {r['probe_minus_random']:+.3f} {r['probe_minus_random_ci']}")
    c = out["calls_to_first_pass"]
    print(f"verifier calls to first pass ({c['n_problems']} problems with a pass): random {c['random']:.2f}, "
          f"confidence {c['confidence']:.2f}, probe {c['probe']:.2f}; saved vs random {c['random_minus_probe']:+.2f} "
          f"{c['random_minus_probe_ci']}")


if __name__ == "__main__":
    main()
