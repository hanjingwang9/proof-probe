"""Re-run Dafny one at a time on attempts recorded as "timeout", and update their rows.

Parallel verification (PROOFPROBE_DAFNY_WORKERS > 1) or a laptop sleeping mid-check can
make an attempt hit the wall-clock limit when it wouldn't on its own. This re-checks those
attempts serially and rewrites {model}_verified.jsonl (the old file is kept as .bak).

    python scripts/recheck_timeouts.py --config configs/llama_main.yaml --model llama
"""
import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proofprobe.cheats import cheat_flags  # noqa: E402
from proofprobe.dafny import run_dafny  # noqa: E402
from proofprobe.io import load_config, read_jsonl, run_dir, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = run_dir(cfg)

    path = d / f"{args.model}_verified.jsonl"
    rows = read_jsonl(path)
    programs = {a["attempt_id"]: a["program"] for a in read_jsonl(d / f"{args.model}_attempts.jsonl")}
    originals = {p["problem_id"]: p["hints_removed"] for p in read_jsonl(d / "problems.jsonl")}

    todo = [i for i, r in enumerate(rows) if r["status"] == "timeout"]
    print(f"{len(todo)} timeouts to re-check one at a time")
    changed = Counter()
    for k, i in enumerate(todo, 1):
        r = rows[i]
        program = programs[r["attempt_id"]]
        result = run_dafny(program, cfg["dafny"])
        changed[result["status"]] += 1
        rows[i] = {
            **r,
            "status": result["status"],
            "reasons": result["reasons"],
            "cheats": cheat_flags(originals[r["problem_id"]], program),
            "dafny_output": result["raw"],
            "rechecked_serially": True,
        }
        print(f"[{k}/{len(todo)}] {r['attempt_id']}: timeout -> {result['status']}", flush=True)

    shutil.copy(path, path.with_suffix(".jsonl.bak"))
    write_jsonl(path, rows)
    print(f"re-check results: {dict(changed)}")


if __name__ == "__main__":
    main()
