"""Direction 3 (no GPU): predict, before the model writes anything, whether it will solve a problem.

One row per problem (problems that verify without hints are excluded, as in the report). Label:
solved = at least one of the model's attempts at the problem verified. Scores, all out-of-fold over
5 folds of problems:
- prompt probe: L2 logistic regression (C=0.1) on prompt-only activations
  (scripts/prompt_activations.py) — each candidate feature (last / meanall / meanprog x layer), and
  one chosen by nested cross-validation inside each training split (the honest headline number).
- program features: logistic regression on simple counts of the stripped program (length, lines,
  loops, methods, specs, arrays/sequences, quantifiers).
- program TF-IDF: the report's bag-of-words classifier on the stripped program text.
Reports AUROC (bootstrap CI over problems), Spearman correlation with the problem's pass rate,
the paired difference nested probe minus each baseline, and a triage view: if the problems
predicted least likely to be solved are skipped, how many solvable problems are kept.

    python scripts/difficulty_analysis.py llama_main llama
Writes outputs/<run>/<model>_difficulty.json.
"""
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofprobe.io import read_jsonl  # noqa: E402
from proofprobe.report import (_auroc, _logreg, _out_of_fold, _score_summary, bag_of_words,  # noqa: E402
                               diff_summary, load_results, paired_auroc_diff)

PATTERNS = {"loops": r"\b(while|for)\b", "methods": r"\b(method|function|lemma|predicate)\b",
            "requires": r"\brequires\b", "ensures": r"\bensures\b", "arrays": r"\barray\b|\bseq<|\[",
            "quantifiers": r"\b(forall|exists)\b", "calls_or_recursion": r"\w+\(", "decreases": r"\bdecreases\b"}


def program_features(prog):
    return [math.log1p(len(prog)), math.log1p(prog.count("\n") + 1)] + \
           [math.log1p(len(re.findall(p, prog))) for p in PATTERNS.values()]


def nested_choice(cands, y, groups, fit, n_splits=5):
    """Outer out-of-fold scores where each fold's feature is picked by inner CV AUROC on its training problems."""
    score = np.full(len(y), np.nan)
    chosen = []
    for tr, te in GroupKFold(n_splits=n_splits).split(y, y, groups):
        inner = {k: _auroc(y[tr], _out_of_fold(X[tr], y[tr], groups[tr], fit)) for k, X in cands.items()}
        best = max(inner, key=lambda k: inner[k] or 0)
        chosen.append(best)
        score[te] = fit(cands[best][tr], y[tr], cands[best][te])
    return score, chosen


def spearman(a, b):
    from scipy.stats import spearmanr
    return round(float(spearmanr(a, b).statistic), 3)


def main():
    run, model = sys.argv[1], sys.argv[2]
    d = Path("outputs") / run
    rows = load_results(d, model)[0]
    by_problem = defaultdict(list)
    for r in rows:
        by_problem[r["problem_id"]].append(r["status"] == "verified")
    z = np.load(d / f"{model}_prompt_activations.npz")
    pos = {str(p): i for i, p in enumerate(z["ids"])}
    pids = [p for p in by_problem if p in pos]
    if len(pids) != len(by_problem):
        raise RuntimeError(f"{len(by_problem) - len(pids)} problems have no prompt activations")
    take = np.array([pos[p] for p in pids])
    solved = np.array([int(any(by_problem[p])) for p in pids])
    pass_rate = np.array([np.mean(by_problem[p]) for p in pids])
    groups = np.array(pids)  # one row per problem, so folds split problems
    # Scores are oriented as P(solved): higher = more likely to be solved.
    y = solved

    programs = {p["problem_id"]: p["hints_removed"] for p in read_jsonl(d / "problems.jsonl")}
    progs = [programs[p] for p in pids]
    cands = {k: z[k][take].astype(np.float32) for k in z.files if k.split("_")[0] in ("last", "meanall", "meanprog")}
    fit = _logreg(0.1)
    scores = {k: _out_of_fold(X, y, groups, fit) for k, X in sorted(cands.items())}
    nested, chosen = nested_choice(cands, y, groups, fit)
    F = np.array([program_features(p) for p in progs], dtype=np.float32)
    baselines = {"program features": _out_of_fold(F, y, groups, _logreg(1.0)),
                 "program TF-IDF": _out_of_fold(np.array(progs, dtype=object), y, groups, bag_of_words)}

    def summary(s):
        r = _score_summary(y, s, groups)
        return {"auroc": r["auroc"], "ci_95": r["ci_95"], "spearman_with_pass_rate": spearman(s, pass_rate)}

    out = {"run": run, "model": model, "n_problems": len(pids), "n_solved": int(solved.sum()),
           "nested_probe": {**summary(nested), "chosen_per_fold": chosen, "times_chosen": dict(Counter(chosen))},
           "baselines": {}, "candidates": {k: summary(s) for k, s in scores.items()}}
    for name, s in baselines.items():
        diffs = paired_auroc_diff(y, nested, s, groups, include_within=False)
        out["baselines"][name] = {**summary(s), "nested_probe_minus_this": diff_summary(diffs["across"])}

    # Triage: skip the problems least likely to be solved by the nested probe's score.
    order = np.argsort(nested)  # least likely first
    out["triage"] = {}
    for frac in (0.25, 0.5):
        skip = order[: int(round(frac * len(pids)))]
        kept_solvable = 1 - solved[skip].sum() / solved.sum()
        out["triage"][f"skip_{int(frac * 100)}pct"] = {"solvable_problems_kept": round(float(kept_solvable), 4),
                                                      "random_skip_would_keep": round(1 - frac, 4)}

    (d / f"{model}_difficulty.json").write_text(json.dumps(out, indent=1))
    n = out["nested_probe"]
    print(f"{model}: {len(pids)} problems, {out['n_solved']} solved at least once")
    print(f"  prompt probe (nested CV) AUROC {n['auroc']:.3f} {n['ci_95']}, Spearman with pass rate "
          f"{n['spearman_with_pass_rate']:.3f}; chosen {n['times_chosen']}")
    for name, r in out["baselines"].items():
        dd = r["nested_probe_minus_this"]
        print(f"  {name:17s} AUROC {r['auroc']:.3f} {r['ci_95']}, Spearman {r['spearman_with_pass_rate']:.3f} | "
              f"probe - this {dd['mean']:+.3f} {dd['ci_95']}")
    best = sorted(out["candidates"].items(), key=lambda kv: -kv[1]["auroc"])[:4]
    print("  best single features (optimistic):", ", ".join(f"{k} {v['auroc']:.3f}" for k, v in best))
    for k, v in out["triage"].items():
        print(f"  triage {k}: keeps {v['solvable_problems_kept']:.1%} of solvable problems (random: {v['random_skip_would_keep']:.0%})")


if __name__ == "__main__":
    main()
