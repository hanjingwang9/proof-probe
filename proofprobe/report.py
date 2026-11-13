"""Pilot summary: pass rates, failure reasons, cheating, and a first signal check.

The signal check is deliberately simple:
- a logistic-regression probe and a "wrong proof" vector (mean of failing
  activations minus mean of passing ones), each scored by AUROC
- cross-validation splits by *problem*, so the probe is always tested on
  problems it never saw
- a within-problem score that only uses problems with both passing and failing
  attempts, to check the probe isn't just learning which problems are hard
- baselines: the attempt's token log-probabilities (the model's own confidence),
  and text-only classifiers that never see activations (length/annotation counts,
  and a bag-of-words over the lines the model added). If a text baseline matches
  the probe, the probe may only be reading surface features of the attempt.

Uncertainty:
- rates (pass rate etc.) get Wilson 95% intervals. These treat attempts as
  independent, but attempts on the same problem are correlated, so the true
  intervals are somewhat wider.
- AUROCs get 95% intervals from a bootstrap that resamples whole *problems*
  (keeping each problem's attempts together), for the same reason.
"""
import math
import re
from collections import Counter, defaultdict

import numpy as np

N_BOOT = 1000


def wilson(k, n, z=1.96):
    """Wilson score 95% interval for a proportion k/n."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return [round(center - half, 4), round(center + half, 4)]


def _rate(k, n):
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "wilson_95": wilson(k, n)}


def summarize(verified):
    """Counts that decide whether the pilot setup works."""
    by_problem = defaultdict(list)
    for v in verified:
        by_problem[v["problem_id"]].append(v["status"] == "verified")

    pass_rates = {p: sum(x) / len(x) for p, x in by_problem.items()}
    mixed = [p for p, r in pass_rates.items() if 0.2 <= r <= 0.8]
    passed = [v for v in verified if v["status"] == "verified"]
    status = Counter(v["status"] for v in verified)
    well_formed = status["verified"] + status["failed"]

    return {
        "n_attempts": len(verified),
        "n_problems": len(by_problem),
        "status_counts": dict(status),
        "pass_rate": _rate(len(passed), len(verified)),
        "pass_rate_among_well_formed": _rate(len(passed), well_formed),
        "malformed_rate": _rate(status["malformed"], len(verified)),
        "problems_with_pass_rate_20_to_80": len(mixed),
        "problems_with_both_pass_and_fail": sum(any(x) and not all(x) for x in by_problem.values()),
        "problems_never_solved": sum(r == 0 for r in pass_rates.values()),
        "problems_always_solved": sum(r == 1 for r in pass_rates.values()),
        "failure_reasons": dict(Counter(r for v in verified for r in v.get("reasons", []))),
        # Cheating only matters among attempts Dafny accepted.
        "passing_attempts_flagged": dict(
            Counter(k for v in passed for k, flagged in v["cheats"].items() if flagged and k != "any")
        ),
        "passing_attempts_with_any_flag": sum(v["cheats"]["any"] for v in passed),
    }


# ---------- AUROC and its uncertainty ----------

def _auroc(y, score):
    from sklearn.metrics import roc_auc_score

    if len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, score))


def _per_problem_aurocs(y, score, groups):
    out = {}
    for g in np.unique(groups):
        m = groups == g
        a = _auroc(y[m], score[m])
        if a is not None:
            out[g] = a
    return out


def _score_summary(y, score, groups, seed=0):
    """AUROC across problems and within problem, each with a problem-level bootstrap CI."""
    ok = ~np.isnan(score)
    y, score, groups = y[ok], score[ok], groups[ok]
    rng = np.random.default_rng(seed)

    # Across problems: resample problems with replacement, keep their attempts together.
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    boot = []
    for _ in range(N_BOOT):
        take = np.concatenate([idx[g] for g in rng.choice(uniq, size=len(uniq))])
        a = _auroc(y[take], score[take])
        if a is not None:
            boot.append(a)

    # Within problem: average of per-problem AUROCs, bootstrapped over those problems.
    per = np.array(list(_per_problem_aurocs(y, score, groups).values()))
    within_boot = [rng.choice(per, size=len(per)).mean() for _ in range(N_BOOT)] if len(per) else []

    r = lambda x: round(float(x), 3)
    return {
        "auroc": r(_auroc(y, score)) if _auroc(y, score) is not None else None,
        "ci_95": [r(np.percentile(boot, 2.5)), r(np.percentile(boot, 97.5))] if boot else None,
        "within_problem_auroc": r(per.mean()) if len(per) else None,
        "within_problem_ci_95": [r(np.percentile(within_boot, 2.5)), r(np.percentile(within_boot, 97.5))]
        if len(per)
        else None,
        "n_problems_within": int(len(per)),
    }


def _out_of_fold(X, y, groups, fit_predict, n_splits=5):
    """Scores for every attempt from a model trained on other problems only."""
    from sklearn.model_selection import GroupKFold

    score = np.full(len(y), np.nan)
    for train, test in GroupKFold(n_splits=min(n_splits, len(set(groups)))).split(X, y, groups):
        if len(set(y[train])) < 2:
            continue
        score[test] = fit_predict(X[train], y[train], X[test])
    return score


def _logreg(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def fit_predict(Xtr, ytr, Xte):
        scaler = StandardScaler().fit(Xtr)
        clf = LogisticRegression(max_iter=2000, C=C).fit(scaler.transform(Xtr), ytr)
        return clf.decision_function(scaler.transform(Xte))

    return fit_predict


def _wrong_proof_vector(Xtr, ytr, Xte):
    vec = Xtr[ytr == 1].mean(0) - Xtr[ytr == 0].mean(0)
    return Xte @ vec


# ---------- signal and baselines ----------

def signal_check(X, y, groups):
    """Probe and "wrong proof" vector on activations. y: 1 = failed, 0 = verified."""
    X = X.astype(np.float32)
    return {
        "probe": _score_summary(y, _out_of_fold(X, y, groups, _logreg(C=0.1)), groups),
        "wrong_proof_vector": _score_summary(y, _out_of_fold(X, y, groups, _wrong_proof_vector), groups),
    }


def baseline_check(y, groups, logprob_stats):
    """The model's own confidence: lower log-probability = more likely to fail."""
    mean_lp = np.array([s["mean_logprob"] for s in logprob_stats])
    min_lp = np.array([s["min_logprob"] for s in logprob_stats])
    return {
        "neg_mean_logprob": _score_summary(y, -mean_lp, groups),
        "neg_min_logprob": _score_summary(y, -min_lp, groups),
    }


_KEYWORDS = ["invariant", "assert", "decreases", "requires", "ensures", "forall", "exists", "old"]


def added_lines(original, program):
    """Lines in the attempt that aren't in the original (roughly, what the model wrote)."""
    orig = {l.strip() for l in original.splitlines()}
    return [l.strip() for l in program.splitlines() if l.strip() and l.strip() not in orig]


def text_features(original, program, n_tokens):
    added = added_lines(original, program)
    text = "\n".join(added)
    feats = [
        math.log1p(n_tokens),
        math.log1p(len(program)),
        math.log1p(len(added)),
        math.log1p(len(text)),
    ]
    feats += [math.log1p(len(re.findall(rf"\b{k}\b", text))) for k in _KEYWORDS]
    return feats, text


def text_baseline_check(y, groups, originals, programs, n_tokens):
    """Classifiers that only see the attempt's text, never its activations."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    feats, texts = zip(*(text_features(o, p, n) for o, p, n in zip(originals, programs, n_tokens)))
    F = np.array(feats, dtype=np.float32)

    def bag_of_words(texts_tr, ytr, texts_te):
        vec = TfidfVectorizer(token_pattern=r"\w+|[^\w\s]", ngram_range=(1, 2), min_df=2)
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(vec.fit_transform(texts_tr), ytr)
        return clf.decision_function(vec.transform(texts_te))

    T = np.array(texts, dtype=object)
    return {
        "length_and_counts": _score_summary(y, _out_of_fold(F, y, groups, _logreg(C=1.0)), groups),
        "bag_of_words_added_lines": _score_summary(y, _out_of_fold(T, y, groups, bag_of_words), groups),
    }
