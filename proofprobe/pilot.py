"""Run the pilot one stage at a time.

    python -m proofprobe.pilot select      --config configs/pilot.yaml
    python -m proofprobe.pilot generate    --config configs/pilot.yaml --model llama
    python -m proofprobe.pilot verify      --config configs/pilot.yaml --model llama
    python -m proofprobe.pilot activations --config configs/pilot.yaml --model llama
    python -m proofprobe.pilot report      --config configs/pilot.yaml --model llama

Each stage reads the previous stage's files from outputs/<run_name>/ and writes
its own, so stages can be rerun (or run on different machines) independently.
"""
import argparse
import json

import numpy as np

from .io import load_config, read_jsonl, run_dir, write_jsonl


def stage_select(cfg, args):
    from .data import select_problems

    problems = select_problems(cfg)
    write_jsonl(run_dir(cfg) / "problems.jsonl", problems)
    print(f"selected {len(problems)} problems")


def stage_generate(cfg, args):
    from .generate import generate_attempts
    from .models import load_model

    mcfg = cfg["models"][args.model]
    problems = read_jsonl(run_dir(cfg) / "problems.jsonl")
    out = run_dir(cfg) / f"{args.model}_attempts.jsonl"

    # Resume: skip problems already written by an earlier (possibly interrupted) run.
    done = {r["problem_id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [p for p in problems if p["problem_id"] not in done]
    print(f"{len(done)} problems already done, {len(todo)} to go")
    if not todo:
        return

    model, tok = load_model(mcfg)
    n = 0
    with open(out, "a") as f:
        for _, rows in generate_attempts(model, tok, mcfg, cfg["generation"], todo):
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
            n += len(rows)
    print(f"wrote {n} attempts")


def stage_verify(cfg, args):
    from tqdm import tqdm

    from .cheats import cheat_flags
    from .dafny import run_dafny

    d = run_dir(cfg)
    originals = {p["problem_id"]: p["hints_removed"] for p in read_jsonl(d / "problems.jsonl")}
    attempts = read_jsonl(d / f"{args.model}_attempts.jsonl")

    # Some problems verify with no annotations at all (14 of 50 in the Llama pilot), so
    # they say nothing about whether the model's annotations are right. Record which.
    baseline_path = d / "problem_baseline.jsonl"
    if not baseline_path.exists():
        write_jsonl(
            baseline_path,
            [
                {"problem_id": pid, "verifies_without_hints": run_dafny(prog, cfg["dafny"])["status"] == "verified"}
                for pid, prog in tqdm(originals.items(), desc="baseline")
            ],
        )

    rows, seen = [], set()
    for att in tqdm(attempts, desc="dafny"):
        program = att["program"]
        # Drop empty and exactly duplicated attempts (same problem, same program).
        key = (att["problem_id"], program)
        if not program or key in seen:
            continue
        seen.add(key)
        result = run_dafny(program, cfg["dafny"])
        rows.append(
            {
                "attempt_id": att["attempt_id"],
                "problem_id": att["problem_id"],
                "status": result["status"],
                "reasons": result["reasons"],
                "cheats": cheat_flags(originals[att["problem_id"]], program),
                "dafny_output": result["raw"],
            }
        )
    write_jsonl(d / f"{args.model}_verified.jsonl", rows)
    print(f"verified {len(rows)} unique attempts (dropped {len(attempts) - len(rows)})")


def stage_activations(cfg, args):
    from .activations import record
    from .models import load_model

    d = run_dir(cfg)
    mcfg = cfg["models"][args.model]
    # Record every attempt that produced a program. This doesn't depend on the verify
    # stage, so generation and activations can run in one GPU job while Dafny runs
    # elsewhere; the report keeps only the well-formed (verified/failed) ones.
    keep = [a for a in read_jsonl(d / f"{args.model}_attempts.jsonl") if a["program"]]

    model, tok = load_model(mcfg)
    arrays, logprob_stats = record(model, tok, mcfg, keep)
    np.savez(d / f"{args.model}_activations.npz", attempt_ids=np.array([a["attempt_id"] for a in keep]), **arrays)
    write_jsonl(d / f"{args.model}_logprobs.jsonl", logprob_stats)
    print(f"saved activations for {len(keep)} attempts")


def stage_report(cfg, args):
    from .report import baseline_check, signal_check, summarize, text_baseline_check

    d = run_dir(cfg)
    verified = read_jsonl(d / f"{args.model}_verified.jsonl")
    trivial = {b["problem_id"] for b in read_jsonl(d / "problem_baseline.jsonl") if b["verifies_without_hints"]}
    verified = [v for v in verified if v["problem_id"] not in trivial]
    report = {"excluded_problems_that_verify_without_hints": sorted(trivial), "summary": summarize(verified)}

    acts_path = d / f"{args.model}_activations.npz"
    if acts_path.exists():
        acts = np.load(acts_path)
        by_id = {v["attempt_id"]: v for v in verified}
        # Keep attempts that Dafny could judge (drops duplicates, malformed, timeouts).
        idx = [
            i for i, a in enumerate(acts["attempt_ids"])
            if a in by_id and by_id[a]["status"] in ("verified", "failed")
        ]
        rows = [by_id[acts["attempt_ids"][i]] for i in idx]
        y = np.array([int(r["status"] == "failed") for r in rows])
        groups = np.array([r["problem_id"] for r in rows])

        report["signal"] = {
            key: signal_check(acts[key][idx], y, groups) for key in acts.files if key != "attempt_ids"
        }
        lp = {s["attempt_id"]: s for s in read_jsonl(d / f"{args.model}_logprobs.jsonl")}
        lp_rows = [lp[r["attempt_id"]] for r in rows]
        report["baseline"] = baseline_check(y, groups, lp_rows)

        programs = {a["attempt_id"]: a["program"] for a in read_jsonl(d / f"{args.model}_attempts.jsonl")}
        originals = {p["problem_id"]: p["hints_removed"] for p in read_jsonl(d / "problems.jsonl")}
        report["text_baseline"] = text_baseline_check(
            y,
            groups,
            [originals[r["problem_id"]] for r in rows],
            [programs[r["attempt_id"]] for r in rows],
            [s["n_tokens"] for s in lp_rows],
        )

    out = d / f"{args.model}_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


STAGES = {
    "select": stage_select,
    "generate": stage_generate,
    "verify": stage_verify,
    "activations": stage_activations,
    "report": stage_report,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--model", help="key under `models:` in the config (e.g. llama, qwen)")
    args = parser.parse_args()
    if args.stage != "select" and not args.model:
        parser.error("--model is required for this stage")
    STAGES[args.stage](load_config(args.config), args)


if __name__ == "__main__":
    main()
