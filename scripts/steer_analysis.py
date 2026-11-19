"""Verify steered attempts with Dafny and compare pass rates across steering conditions.

Every attempt is verified (identical programs are run once and the result reused, so
duplicates across conditions don't distort anything). For each condition we report:

- pass rate (verified / all attempts) and malformed rate, with Wilson 95% intervals
- the cheat flags among passing attempts (steering might push toward gaming the verifier)
- the difference in pass rate vs. the unsteered condition, paired by problem: the mean over
  problems of (condition rate - none rate), with a 95% bootstrap interval over problems

    PROOFPROBE_DAFNY_WORKERS=3 python scripts/steer_analysis.py --config configs/llama_steer.yaml --model llama
Writes outputs/<run>/<model>_steer_verified.jsonl and <model>_steer_report.json.
"""
import argparse
import json
import math
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proofprobe.cheats import cheat_flags, copied_prompt_example  # noqa: E402
from proofprobe.dafny import run_dafny  # noqa: E402
from proofprobe.io import load_config, read_jsonl, run_dir, write_jsonl  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    c = (k + z * z / 2) / (n + z * z)
    h = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
    return [round(c - h, 4), round(c + h, 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = run_dir(cfg)
    originals = {p["problem_id"]: p["hints_removed"] for p in read_jsonl(d / "problems.jsonl")}
    attempts = read_jsonl(d / f"{args.model}_steer_attempts.jsonl")

    out_path = d / f"{args.model}_steer_verified.jsonl"
    cache = {}
    if out_path.exists():  # resume: reuse earlier results by program text
        for r in read_jsonl(out_path):
            cache[r["program"]] = {"status": r["status"], "reasons": r["reasons"]}
    todo = sorted({a["program"] for a in attempts if a["program"] and a["program"] not in cache})
    print(f"{len(attempts)} attempts, {len(todo)} distinct programs to verify")
    workers = int(os.environ.get("PROOFPROBE_DAFNY_WORKERS", "1"))
    from tqdm import tqdm

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for prog, res in zip(todo, tqdm(pool.map(lambda p: run_dafny(p, cfg["dafny"]), todo), total=len(todo), desc="dafny")):
            cache[prog] = {"status": res["status"], "reasons": res["reasons"]}

    rows = []
    for a in attempts:
        orig = originals[a["problem_id"]]
        if not a["program"]:
            res = {"status": "malformed", "reasons": []}
        else:
            res = cache[a["program"]]
        rows.append({
            "attempt_id": a["attempt_id"], "problem_id": a["problem_id"], "condition": a["condition"],
            "program": a["program"], "status": res["status"], "reasons": res["reasons"],
            "copied_prompt_example": bool(a["program"]) and copied_prompt_example(orig, a["program"]),
            "cheats": cheat_flags(orig, a["program"]) if a["program"] else None,
            "n_new_tokens": a["n_new_tokens"],
        })
    write_jsonl(out_path, rows)

    conds = [c["name"] for c in cfg["steering"]["conditions"]]
    by = defaultdict(list)
    for r in rows:
        by[(r["condition"], r["problem_id"])].append(r)
    problems = sorted({r["problem_id"] for r in rows})
    complete = [p for p in problems if all((c, p) in by for c in conds)]

    def rate(rs):
        # A copied prompt example isn't an attempt at the problem: count it as not passing.
        return np.mean([r["status"] == "verified" and not r["copied_prompt_example"] for r in rs])

    rng = np.random.default_rng(0)
    report = {"n_problems_complete": len(complete), "conditions": {}}
    base = np.array([rate(by[("none", p)]) for p in complete])
    for c in conds:
        rs = [r for p in complete for r in by[(c, p)]]
        n = len(rs)
        k_pass = sum(r["status"] == "verified" and not r["copied_prompt_example"] for r in rs)
        k_mal = sum(r["status"] == "malformed" for r in rs)
        passing = [r for r in rs if r["status"] == "verified" and not r["copied_prompt_example"]]
        per = np.array([rate(by[(c, p)]) for p in complete])
        diff = per - base
        boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
        report["conditions"][c] = {
            "n": n,
            "pass_rate": round(k_pass / n, 4), "pass_ci": wilson(k_pass, n),
            "malformed_rate": round(k_mal / n, 4), "malformed_ci": wilson(k_mal, n),
            "copied_prompt_example": sum(r["copied_prompt_example"] for r in rs),
            "passing_with_cheat_flag": sum(bool(r["cheats"] and r["cheats"]["any"]) for r in passing),
            "mean_new_tokens": round(float(np.mean([r["n_new_tokens"] for r in rs])), 1),
            "diff_vs_none": round(float(diff.mean()), 4),
            "diff_vs_none_ci": [round(float(x), 4) for x in np.percentile(boots, [2.5, 97.5])],
        }
    (d / f"{args.model}_steer_report.json").write_text(json.dumps(report, indent=2))
    print(f"{len(complete)} problems with every condition")
    print(f"{'condition':15} {'pass':>6} {'95% CI':>16} {'vs none':>8} {'95% CI':>18} {'malformed':>9} {'tokens':>6}")
    for c, v in report["conditions"].items():
        print(f"{c:15} {v['pass_rate']:6.3f} {str(v['pass_ci']):>16} {v['diff_vs_none']:+8.3f} {str(v['diff_vs_none_ci']):>18} "
              f"{v['malformed_rate']:9.3f} {v['mean_new_tokens']:6.0f}")


if __name__ == "__main__":
    main()
