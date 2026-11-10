"""Pilot summary: pass rates, failure reasons, cheating, and a first signal check.

The signal check is deliberately simple:
- a logistic-regression probe and a "wrong proof" vector (mean of failing
  activations minus mean of passing ones), each scored by AUROC
- cross-validation splits by *problem*, so the probe is always tested on
  problems it never saw
- baselines: the attempt's mean and minimum token log-probability
- a within-problem score that only uses problems with both passing and failing
  attempts, to check the probe isn't just learning which problems are hard
"""
from collections import Counter, defaultdict

import numpy as np


def summarize(verified):
    """Counts that decide whether the pilot setup works."""
    by_problem = defaultdict(list)
    for v in verified:
        by_problem[v["problem_id"]].append(v["status"] == "verified")

    pass_rates = {p: sum(x) / len(x) for p, x in by_problem.items()}
    mixed = [p for p, r in pass_rates.items() if 0.2 <= r <= 0.8]
    passed = [v for v in verified if v["status"] == "verified"]

    return {
        "n_attempts": len(verified),
        "n_problems": len(by_problem),
        "status_counts": dict(Counter(v["status"] for v in verified)),
        "overall_pass_rate": len(passed) / max(len(verified), 1),
        "problems_with_pass_rate_20_to_80": len(mixed),
        "problems_never_solved": sum(r == 0 for r in pass_rates.values()),
        "problems_always_solved": sum(r == 1 for r in pass_rates.values()),
        "failure_reasons": dict(Counter(r for v in verified for r in v.get("reasons", []))),
        # Cheating only matters among attempts Dafny accepted.
        "passing_attempts_flagged": dict(
            Counter(k for v in passed for k, flagged in v["cheats"].items() if flagged and k != "any")
        ),
        "passing_attempts_with_any_flag": sum(v["cheats"]["any"] for v in passed),
    }


def _auroc(y, score):
    from sklearn.metrics import roc_auc_score

    if len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, score))


def signal_check(X, y, groups, n_splits=5, seed=0):
    """Out-of-fold failure scores from a probe and from a diff-of-means vector.

    X: [n, d] activations; y: 1 = failed, 0 = verified; groups: problem ids.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    X = X.astype(np.float32)
    probe_score = np.full(len(y), np.nan)
    vector_score = np.full(len(y), np.nan)

    n_groups = len(set(groups))
    for train, test in GroupKFold(n_splits=min(n_splits, n_groups)).split(X, y, groups):
        if len(set(y[train])) < 2:
            continue
        scaler = StandardScaler().fit(X[train])
        clf = LogisticRegression(max_iter=2000, C=0.1)
        clf.fit(scaler.transform(X[train]), y[train])
        probe_score[test] = clf.decision_function(scaler.transform(X[test]))

        wrong_proof_vec = X[train][y[train] == 1].mean(0) - X[train][y[train] == 0].mean(0)
        vector_score[test] = X[test] @ wrong_proof_vec

    ok = ~np.isnan(probe_score)
    return {
        "probe_auroc": _auroc(y[ok], probe_score[ok]),
        "vector_auroc": _auroc(y[ok], vector_score[ok]),
        "probe_auroc_within_problem": _within_problem_auroc(y[ok], probe_score[ok], groups[ok]),
    }


def _within_problem_auroc(y, score, groups):
    """Average AUROC over problems that have both passing and failing attempts."""
    scores = []
    for g in set(groups):
        m = groups == g
        a = _auroc(y[m], score[m])
        if a is not None:
            scores.append(a)
    return float(np.mean(scores)) if scores else None


def baseline_check(y, logprob_stats):
    """Lower log-probability = less confident = more likely to fail."""
    mean_lp = np.array([s["mean_logprob"] for s in logprob_stats])
    min_lp = np.array([s["min_logprob"] for s in logprob_stats])
    return {
        "neg_mean_logprob_auroc": _auroc(y, -mean_lp),
        "neg_min_logprob_auroc": _auroc(y, -min_lp),
    }
