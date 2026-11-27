"""Per-failure-type steering: does steering toward reason R make failures more often R?

Reads <model>_steer_verified.jsonl (from steer_analysis.py). For each condition and each failure
type R: among *failed* attempts, the share that fail with R (an attempt can have several reasons).
Compared with the unsteered condition paired by problem: mean over problems that have failures
in both conditions of (share in condition - share in none), with a 95% bootstrap interval over
problems. The diagonal (condition R_3, reason R) is the test; off-diagonals show whether a
direction does something specific or just moves along the shared postcondition-vs-loop axis.

    python scripts/steer_reason_shares.py configs/llama_steer_reasons.yaml llama
Writes outputs/<run>/<model>_steer_reason_shares.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofprobe.io import load_config, read_jsonl, run_dir  # noqa: E402

REASONS = ["postcondition", "invariant_on_entry", "invariant_not_maintained", "index_out_of_range"]
cfg, model = load_config(sys.argv[1]), sys.argv[2]
d = run_dir(cfg)
rows = read_jsonl(d / f"{model}_steer_verified.jsonl")
conds = [c["name"] for c in cfg["steering"]["conditions"]]
fails = {}  # (cond, problem) -> list of reason lists
for r in rows:
    if r["status"] == "failed":
        fails.setdefault((r["condition"], r["problem_id"]), []).append(r["reasons"])
problems = sorted({r["problem_id"] for r in rows})
rng = np.random.default_rng(0)


def share(rs, reason):
    return np.mean([reason in x for x in rs])


out = {"run": cfg["run_name"], "conditions": {}}
for c in conds:
    allf = [x for p in problems for x in fails.get((c, p), [])]
    out["conditions"][c] = {"n_failed": len(allf), "shares": {}, "paired_vs_none": {}}
    for R in REASONS:
        out["conditions"][c]["shares"][R] = round(float(share(allf, R)), 3) if allf else None
        if c == "none":
            continue
        ps = [p for p in problems if fails.get((c, p)) and fails.get(("none", p))]
        diff = np.array([share(fails[(c, p)], R) - share(fails[("none", p)], R) for p in ps])
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
        out["conditions"][c]["paired_vs_none"][R] = {
            "mean_diff": round(float(diff.mean()), 3),
            "ci_95": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
            "n_problems": len(ps)}
(d / f"{model}_steer_reason_shares.json").write_text(json.dumps(out, indent=1))

print("share of failed attempts with each reason (paired diff vs none, 95% CI)")
print(f"{'condition':28}{'n_fail':>7}  " + "  ".join(f"{R[:22]:>30}" for R in REASONS))
for c in conds:
    o = out["conditions"][c]
    cells = []
    for R in REASONS:
        s = o["shares"][R]
        if c == "none" or s is None:
            cells.append(f"{s if s is not None else '-':>30}")
        else:
            pv = o["paired_vs_none"][R]
            cells.append(f"{s:.2f} ({pv['mean_diff']:+.2f} [{pv['ci_95'][0]:+.2f},{pv['ci_95'][1]:+.2f}])".rjust(30))
    print(f"{c:28}{o['n_failed']:>7}  " + "  ".join(cells))
