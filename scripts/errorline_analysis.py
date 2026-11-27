"""Error-line check, step 3 (laptop): is the probe's per-token signal highest on the line Dafny flags?

For each failing attempt (per-token values from errorline_tokens.py, each from the probe that
never saw the attempt's problem):
- tokens are assigned to program lines (by their first non-space character; whitespace-only
  tokens and text outside the program are skipped), and each line gets the mean probe value
  of its tokens, and the mean surprise (-log-prob) as a comparison;
- each line Dafny reports an error on ("attempt.dfy(L,C): Error", not "Related location") is
  ranked among the attempt's lines: percentile 1 = highest of all lines, 0 = lowest, chance 0.5.

Reported (mean over problems of per-problem means, 95% bootstrap CI over problems):
- all lines: the error line vs every line of the attempt;
- added lines: only error lines the model wrote (not in the original program), ranked among the
  lines the model added. This controls for "the probe is just high on annotation lines";
- by error type (from Dafny's message), and a top-1 hit rate vs its chance level.
Also checks that the per-token values average to the out-of-fold scores.

    python scripts/errorline_analysis.py
Writes outputs/llama_errorline/errorline_report.json.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofprobe.io import read_jsonl  # noqa: E402
from proofprobe.report import _logreg, _out_of_fold, load_results  # noqa: E402
from proofprobe.tokens import token_texts  # noqa: E402

d, D = Path("outputs") / "llama_main", Path("outputs") / "llama_errorline"
ERR = re.compile(r"attempt\.dfy\((\d+),\d+\): Error: ([^\n]*)")
KINDS = [("invariant_on_entry", r"on entry"), ("invariant_not_maintained", r"maintained"),
         ("index_out_of_range", r"index out of range"), ("postcondition", r"postcondition"),
         ("decreases", r"decrease|terminat")]
rng = np.random.default_rng(0)


def kind(msg):
    return next((k for k, pat in KINDS if re.search(pat, msg)), "other")


def pct_rank(vals, i, cand):
    """Percentile of vals[i] among vals[cand] (excluding i itself); ties count half."""
    others = [vals[j] for j in cand if j != i]
    if not others:
        return None
    o = np.array(others)
    return float(((o < vals[i]).sum() + 0.5 * (o == vals[i]).sum()) / len(o))


def summarize(per_attempt):
    """per_attempt: list of (problem, value). Mean over problems, bootstrap CI over problems."""
    by = defaultdict(list)
    for p, v in per_attempt:
        by[p].append(v)
    pm = np.array([np.mean(v) for v in by.values()])
    if len(pm) == 0:
        return None
    boot = [pm[rng.integers(0, len(pm), len(pm))].mean() for _ in range(2000)]
    return {"mean": round(float(pm.mean()), 3), "ci_95": [round(float(np.percentile(boot, q)), 3) for q in (2.5, 97.5)],
            "n_attempts": len(per_attempt), "n_problems": len(pm)}


raw = {r["attempt_id"]: r for r in read_jsonl(d / "llama_verified.jsonl")}
att = {a["attempt_id"]: a for a in read_jsonl(d / "llama_attempts.jsonl")}
orig = {p["problem_id"]: {ln.strip() for ln in p["hints_removed"].splitlines()} for p in read_jsonl(d / "problems.jsonl")}
toks = read_jsonl(D / "errorline_tokens.jsonl")

# check: per-token values average to the out-of-fold scores
ver = {v["attempt_id"]: v for v in load_results(d, "llama")[0] if v["status"] in ("verified", "failed")}
acts = np.load(d / "llama_activations.npz")
idx = [i for i, a in enumerate(acts["attempt_ids"]) if a in ver]
ids = [str(acts["attempt_ids"][i]) for i in idx]
y = np.array([int(ver[a]["status"] == "failed") for a in ids])
g = np.array([ver[a]["problem_id"] for a in ids])
oof = dict(zip(ids, _out_of_fold(acts["mean_L15"][idx].astype(np.float32), y, g, _logreg(0.1))))
diff = np.array([abs(np.mean(r["probe"]) - oof[r["attempt_id"]]) for r in toks])
print(f"check: |mean per-token probe - out-of-fold score| max {diff.max():.4f}, median {np.median(diff):.5f}")

res = defaultdict(list)  # (metric, subset) -> [(problem, value)]
skipped = defaultdict(int)
for r in toks:
    a = att[r["attempt_id"]]
    comp, prog, p = a["completion"], a["program"], a["problem_id"]
    texts = token_texts(r["tokens"])
    if "".join(texts) != comp:
        skipped["token text != completion"] += 1
        continue
    off = comp.find(prog)
    starts = np.cumsum([0] + [len(t) for t in texts])[:-1]
    line_start = np.cumsum([0] + [len(ln) + 1 for ln in prog.split("\n")])  # char offset of each line in prog
    lines = prog.split("\n")
    line_tok = defaultdict(list)
    for j, (s, t) in enumerate(zip(starts, texts)):
        k = len(t) - len(t.lstrip())
        if k == len(t):
            continue  # whitespace only
        c = s + k - off
        if 0 <= c < len(prog):
            line_tok[int(np.searchsorted(line_start, c, side="right")) - 1].append(j)
    cand = sorted(line_tok)
    probe = {i: np.mean([r["probe"][j] for j in line_tok[i]]) for i in cand}
    surp = {i: -np.mean([r["logprob"][j] for j in line_tok[i]]) for i in cand}
    added = [i for i in cand if lines[i].strip() not in orig[p]]
    errs = {}
    for m in ERR.finditer(raw[r["attempt_id"]]["dafny_output"]):
        errs.setdefault(int(m.group(1)) - 1, kind(m.group(2)))
    errs = {i: k for i, k in errs.items() if i in probe}
    if not errs or len(cand) < 2:
        skipped["no error line with tokens"] += 1
        continue
    for name, vals in (("probe", probe), ("surprise", surp)):
        ranks = [pct_rank(vals, i, cand) for i in errs]
        res[(name, "all lines")].append((p, np.mean(ranks)))
        for k in set(errs.values()):
            res[(name, f"all lines: {k}")].append((p, np.mean([pct_rank(vals, i, cand) for i, kk in errs.items() if kk == k])))
        ea = [i for i in errs if i in added]
        if ea and len(added) >= 2:
            res[(name, "added lines")].append((p, np.mean([pct_rank(vals, i, added) for i in ea])))
        top = max(cand, key=lambda i: vals[i])
        res[(name, "top-1 hit")].append((p, float(top in errs)))
    res[("chance", "top-1 hit")].append((p, len(errs) / len(cand)))

report = {"n_attempts": len(toks), "skipped": dict(skipped), "check_max_abs_diff": round(float(diff.max()), 4),
          "note": "percentile of the error line among the attempt's lines; 0.5 = chance, 1 = always the highest line",
          "results": {f"{m} | {s}": summarize(v) for (m, s), v in sorted(res.items())}}
(D / "errorline_report.json").write_text(json.dumps(report, indent=1))
print(f"{len(toks)} attempts, skipped {dict(skipped)}")
for k, v in report["results"].items():
    if v:
        print(f"{k:50} {v['mean']:.3f} [{v['ci_95'][0]:.3f}, {v['ci_95'][1]:.3f}]  n={v['n_attempts']} ({v['n_problems']} problems)")
