"""Are the top SAE features just syntax? A check that needs no LLM.

For each top feature from `sae_report` (fail vs. pass, and each failure reason vs. other
failures), we look at the token where it fires most in each attempt:

- top_token, top_token_share: the most common such token and how often it is the max
  (e.g. 0.8 = in 80% of attempts the feature peaks on `<`)
- token_corr: correlation, across attempts, between the feature's mean activation and how
  often that token appears in the attempt (count / length)
- t_before / t_after: the feature's within-problem t-statistic (as in sae_report), before and
  after regressing out the token's frequency. If t_after is near 0, the feature's link to
  failure is explained by "how often this token appears", i.e. it's syntax that a text
  baseline could see. If t stays large, the feature carries something beyond that count.
- token_t: the same within-problem t for the token frequency itself

Verdict per feature:
- "syntax": peaks on one token in >= 50% of attempts and |t_after| < 2
- "token-anchored, survives": peaks on one token in >= 50% of attempts but |t_after| >= 2
- "not token-specific": peaks on varied tokens (share < 50%)

    python scripts/feature_syntax_check.py llama_main llama
Writes outputs/<run>/<model>_feature_syntax.json and prints a summary.
"""
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proofprobe.io import read_jsonl  # noqa: E402
from proofprobe.report import load_results  # noqa: E402
from proofprobe.sae import load_feature_matrix  # noqa: E402
from proofprobe.sae_analysis import detokenize  # noqa: E402

run, model = sys.argv[1], sys.argv[2]
TOP_FAIL, TOP_REASON = 25, 10
d = Path("outputs") / run
sae_report = json.loads((d / f"{model}_sae_report.json").read_text())
rows = [r for r in load_results(d, model)[0] if r["status"] in ("verified", "failed")]
status = {r["attempt_id"]: r for r in rows}
tokens = {t["attempt_id"]: t["tokens"] for t in read_jsonl(d / f"{model}_tokens.jsonl")}

_norm_cache = {}


def norm(tok):
    if tok not in _norm_cache:
        s = detokenize([tok])
        _norm_cache[tok] = s.strip() or repr(s)
    return _norm_cache[tok]


# Each attempt's tokens as integer ids of their normalized text, computed once.
_vocab = {}
tok_ids = {a: np.array([_vocab.setdefault(norm(t), len(_vocab)) for t in ts], dtype=np.int32) for a, ts in tokens.items()}


def within_t(v, y, groups):
    """Within-problem t-statistic of mean(v | y=1) - mean(v | y=0), as in sae_analysis.rank_features."""
    diffs = []
    for g in np.unique(groups):
        m = groups == g
        pos, neg = m & (y == 1), m & (y == 0)
        if pos.any() and neg.any():
            diffs.append(v[pos].mean() - v[neg].mean())
    diffs = np.array(diffs)
    if len(diffs) < 3 or diffs.std(ddof=1) == 0:
        return 0.0
    return float(diffs.mean() / (diffs.std(ddof=1) / math.sqrt(len(diffs))))


def check(feature, z, ids, y, groups, X_mean):
    pos = z["_pos"]
    peaks = []
    for a in ids:
        i = pos[a]
        lo, hi = z["indptr"][i], z["indptr"][i + 1]
        j = np.searchsorted(z["feature"][lo:hi], feature)
        if j < hi - lo and z["feature"][lo + j] == feature:
            peaks.append(norm(tokens[a][int(z["argmax"][lo + j])]))
    if not peaks:
        return None
    counts = Counter(peaks)
    top, n_top = counts.most_common(1)[0]
    tid = _vocab[top]
    freq = np.array([np.count_nonzero(tok_ids[a] == tid) / max(1, len(tok_ids[a])) for a in ids])
    m = X_mean
    corr = float(np.corrcoef(m, freq)[0, 1]) if m.std() > 0 and freq.std() > 0 else 0.0
    A = np.column_stack([np.ones_like(freq), freq])
    resid = m - A @ np.linalg.lstsq(A, m, rcond=None)[0]
    share = n_top / len(peaks)
    t_before, t_after = within_t(m, y, groups), within_t(resid, y, groups)
    if share >= 0.5:
        verdict = "syntax" if abs(t_after) < 2 else "token-anchored, survives"
    else:
        verdict = "not token-specific"
    return {
        "feature": int(feature), "n_active": len(peaks), "top_token": top, "top_token_share": round(share, 2),
        "top3": [[t, round(c / len(peaks), 2)] for t, c in counts.most_common(3)],
        "token_corr": round(corr, 2), "t_before": round(t_before, 1), "t_after": round(t_after, 1),
        "token_t": round(within_t(freq, y, groups), 1), "verdict": verdict,
    }


out = {}
for L in [k[1:] for k in sae_report if k.startswith("L") and k[1:].isdigit()]:
    # Load every array once: indexing an NpzFile re-reads (and decompresses) the array each time.
    with np.load(d / f"{model}_sae_L{L}.npz") as f:
        z = {k: f[k] for k in f.files}
    z["_pos"] = {a: i for i, a in enumerate(z["attempt_ids"])}
    zids = set(z["attempt_ids"])
    out[f"L{L}"] = {}
    # Fail vs pass, among verified/failed attempts.
    ids = [r["attempt_id"] for r in rows if r["attempt_id"] in zids]
    y = np.array([int(status[a]["status"] == "failed") for a in ids])
    groups = np.array([status[a]["problem_id"] for a in ids])
    Xm = load_feature_matrix(d / f"{model}_sae_L{L}.npz", stat="mean", attempt_ids=ids)[0]
    fvp = sae_report[f"L{L}"]["fail_vs_pass"]
    res = []
    for side, label in [("higher_in_positive", "higher in failing"), ("higher_in_negative", "higher in passing")]:
        for f in fvp[side][:TOP_FAIL]:
            r = check(f["feature"], z, ids, y, groups, np.asarray(Xm[:, f["feature"]].todense()).ravel())
            if r:
                r.update({"direction": label, "q": f["q"]})
                res.append(r)
    out[f"L{L}"]["fail_vs_pass"] = res
    # Each failure reason vs other failures.
    fids = [a for a in ids if status[a]["status"] == "failed"]
    Xf = load_feature_matrix(d / f"{model}_sae_L{L}.npz", stat="mean", attempt_ids=fids)[0]
    gf = np.array([status[a]["problem_id"] for a in fids])
    out[f"L{L}"]["reasons"] = {}
    for reason, rr in sae_report[f"L{L}"]["reasons"].items():
        if "higher_in_positive" not in rr:
            continue
        yr = np.array([int(reason in status[a]["reasons"]) for a in fids])
        res = []
        for f in rr["higher_in_positive"][:TOP_REASON]:
            if f["q"] >= 0.05:
                continue
            r = check(f["feature"], z, fids, yr, gf, np.asarray(Xf[:, f["feature"]].todense()).ravel())
            if r:
                r["q"] = f["q"]
                res.append(r)
        out[f"L{L}"]["reasons"][reason] = res

(d / f"{model}_feature_syntax.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for L, v in out.items():
    print(f"== {L}")
    for label in ["higher in failing", "higher in passing"]:
        rs = [r for r in v["fail_vs_pass"] if r["direction"] == label]
        print(f"  fail vs pass, {label} (top {len(rs)}): {dict(Counter(r['verdict'] for r in rs))}")
        for r in rs[:6]:
            print(f"    #{r['feature']:5} q={r['q']:.0e} peaks on {r['top_token']!r} ({r['top_token_share']:.0%}), "
                  f"t {r['t_before']:+.1f} -> {r['t_after']:+.1f} after token count (token alone {r['token_t']:+.1f})")
    for reason, rs in v["reasons"].items():
        if rs:
            print(f"  reason {reason:25} (top {len(rs)}): {dict(Counter(r['verdict'] for r in rs))}; "
                  f"top tokens {[r['top_token'] for r in rs[:5]]}")
