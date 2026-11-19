"""Which SAE features differ between attempts? (questions 2 and 3)

Main tool: a *within-problem* comparison. For every problem that has attempts in both
groups (e.g. failed and verified), take the difference in a feature's mean activation
between the groups, then average those differences over problems. This avoids the
easy confound where a feature just encodes which problem it is (some problems are
harder, and their attempts fail more).

For each feature we report:
- effect: average within-problem difference, divided by the feature's overall std
  (so effects are comparable across features)
- t and p: from the spread of per-problem differences (one-sample t-test across
  problems), plus Benjamini-Hochberg q-values because we test thousands of features
- how often the feature is active, and its correlation with attempt length (a feature
  that mostly tracks length is less interesting; the text baseline showed length alone
  predicts failure fairly well)
- a Neuronpedia link, where Llama Scope features have auto-generated explanations

Plus a probe on SAE features (L1 logistic regression), to compare with the probe on
raw activations: if it does about as well, the signal survives in the SAE basis.
"""
import math

import numpy as np

NEURONPEDIA = "https://www.neuronpedia.org/llama3.1-8b/{layer}-llamascope-res-32k/{index}"


def _dense_active(X, min_attempts):
    """Keep features active on at least `min_attempts` attempts. Returns (dense X, kept indices)."""
    nnz = np.asarray((X > 0).sum(0)).ravel()
    keep = np.flatnonzero(nnz >= min_attempts)
    return np.asarray(X[:, keep].todense(), dtype=np.float32), keep


def within_problem_effects(X, y, groups):
    """Per-feature within-problem difference (mean of y==1 minus mean of y==0).

    X: dense (attempts x features). Returns (diffs: problems x features, problem ids)
    using only problems that have both classes.
    """
    diffs, used = [], []
    for g in np.unique(groups):
        m = groups == g
        pos, neg = m & (y == 1), m & (y == 0)
        if pos.any() and neg.any():
            diffs.append(X[pos].mean(0) - X[neg].mean(0))
            used.append(g)
    return np.array(diffs), used


def _bh(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1.0)
    return out


def rank_features(X, y, groups, n_tokens=None, min_attempts=10, top=25, layer=None):
    """Rank SAE features by within-problem difference between y==1 and y==0 attempts.

    X: scipy sparse (attempts x d_sae). Returns a dict with the top features in each
    direction and summary counts.
    """
    from scipy import stats

    Xd, keep = _dense_active(X, min_attempts)
    diffs, used = within_problem_effects(Xd, y, groups)
    n_prob = len(used)
    if n_prob < 3:
        return {"n_problems": n_prob, "note": "fewer than 3 problems with both groups; nothing to rank"}

    sd = Xd.std(0) + 1e-6
    mean_diff = diffs.mean(0)
    se = diffs.std(0, ddof=1) / math.sqrt(n_prob) + 1e-12
    t = mean_diff / se
    p = 2 * stats.t.sf(np.abs(t), df=n_prob - 1)
    q = _bh(p)
    active_frac = (Xd > 0).mean(0)
    length_corr = None
    if n_tokens is not None:
        L = np.log1p(np.asarray(n_tokens, dtype=np.float32))
        Lc = (L - L.mean()) / (L.std() + 1e-9)
        Xc = (Xd - Xd.mean(0)) / sd
        length_corr = (Xc * Lc[:, None]).mean(0)

    def row(j):
        r = {
            "feature": int(keep[j]),
            "effect": round(float(mean_diff[j] / sd[j]), 3),
            "t": round(float(t[j]), 2),
            "p": float(f"{p[j]:.2g}"),
            "q": float(f"{q[j]:.2g}"),
            "problems_positive": int((diffs[:, j] > 0).sum()),
            "active_frac": round(float(active_frac[j]), 3),
        }
        if length_corr is not None:
            r["length_corr"] = round(float(length_corr[j]), 2)
        if layer is not None:
            r["neuronpedia"] = NEURONPEDIA.format(layer=layer, index=int(keep[j]))
        return r

    order = np.argsort(t)
    return {
        "n_problems": n_prob,
        "n_features_tested": int(len(keep)),
        "n_q_below_0.05": int((q < 0.05).sum()),
        "higher_in_positive": [row(j) for j in order[::-1][:top]],
        "higher_in_negative": [row(j) for j in order[:top]],
    }


def sae_probe(X, y, groups, min_attempts=10):
    """Probes on log1p(SAE features), scored like the dense probe.

    - "dense_settings": L2 logistic regression with C=0.1, the same settings as the
      probe on raw activations, so the two are directly comparable
    - "sparse": L1 with C=1.0 (a few dozen features per fold), to see how much of the
      signal a small set of features carries. A stronger penalty (C=0.05) zeroed out
      every feature on llama_v2. Both settings were chosen after seeing llama_v2, so
      treat llama_v2 as exploratory and the main run as the test.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from .report import _logreg, _out_of_fold, _score_summary

    Xd, _ = _dense_active(X, min_attempts)
    Xd = np.log1p(np.maximum(Xd, 0))
    n_used = []

    def sparse(Xtr, ytr, Xte):
        scaler = StandardScaler().fit(Xtr)
        clf = LogisticRegression(penalty="l1", solver="liblinear", C=1.0, max_iter=2000)
        clf.fit(scaler.transform(Xtr), ytr)
        n_used.append(int((clf.coef_ != 0).sum()))
        return clf.decision_function(scaler.transform(Xte))

    out = {
        "dense_settings": _score_summary(y, _out_of_fold(Xd, y, groups, _logreg(C=0.1)), groups),
        "sparse": _score_summary(y, _out_of_fold(Xd, y, groups, sparse), groups),
    }
    out["sparse"]["features_used_per_fold"] = n_used
    return out


def top_contexts(feature, z, token_rows_by_id, attempt_ids, k=5, window=8):
    """The k attempts where a feature's max activation is highest, with the tokens around the max.

    z: the loaded SAE npz (with feature/max/argmax/indptr/attempt_ids).
    """
    hits = []
    ids = list(z["attempt_ids"])
    wanted = set(attempt_ids)
    for i, a in enumerate(ids):
        if a not in wanted:
            continue
        lo, hi = z["indptr"][i], z["indptr"][i + 1]
        j = np.searchsorted(z["feature"][lo:hi], feature)
        if j < hi - lo and z["feature"][lo + j] == feature:
            hits.append((float(z["max"][lo + j]), a, int(z["argmax"][lo + j])))
    hits.sort(reverse=True)
    out = []
    for val, a, pos in hits[:k]:
        toks = token_rows_by_id[a]
        left = detokenize(toks[max(0, pos - window) : pos])
        mid = detokenize(toks[pos : pos + 1])
        right = detokenize(toks[pos + 1 : pos + 1 + window // 2])
        out.append({"attempt_id": a, "max": round(val, 2), "context": f"{left}[[{mid}]]{right}".replace("\n", "\\n")})
    return out


def _byte_decoder():
    """Inverse of the byte-to-character table used by byte-level BPE tokenizers (GPT-2, Llama 3)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTE_DECODER = _byte_decoder()


def detokenize(tokens):
    """Token strings (as saved by the sae stage) back to text."""
    data = bytes(_BYTE_DECODER.get(ch, ord("?")) for t in tokens for ch in t)
    return data.decode("utf-8", errors="replace")
