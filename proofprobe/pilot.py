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
    model, tok = load_model(mcfg)
    rows = generate_attempts(model, tok, mcfg, cfg["generation"], problems)
    write_jsonl(run_dir(cfg) / f"{args.model}_attempts.jsonl", rows)
    print(f"wrote {len(rows)} attempts")


def stage_verify(cfg, args):
    from tqdm import tqdm

    from .cheats import cheat_flags
    from .dafny import run_dafny

    d = run_dir(cfg)
    originals = {p["problem_id"]: p["hints_removed"] for p in read_jsonl(d / "problems.jsonl")}
    attempts = read_jsonl(d / f"{args.model}_attempts.jsonl")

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
    attempts = {a["attempt_id"]: a for a in read_jsonl(d / f"{args.model}_attempts.jsonl")}
    # Only well-formed attempts (verified or failed) are useful for probing.
    keep = [v for v in read_jsonl(d / f"{args.model}_verified.jsonl") if v["status"] in ("verified", "failed")]

    model, tok = load_model(mcfg)
    arrays, logprob_stats = record(model, tok, mcfg, [attempts[v["attempt_id"]] for v in keep])
    np.savez(d / f"{args.model}_activations.npz", attempt_ids=np.array([v["attempt_id"] for v in keep]), **arrays)
    write_jsonl(d / f"{args.model}_logprobs.jsonl", logprob_stats)
    print(f"saved activations for {len(keep)} attempts")


def stage_report(cfg, args):
    from .report import baseline_check, signal_check, summarize

    d = run_dir(cfg)
    verified = read_jsonl(d / f"{args.model}_verified.jsonl")
    report = {"summary": summarize(verified)}

    acts_path = d / f"{args.model}_activations.npz"
    if acts_path.exists():
        acts = np.load(acts_path)
        by_id = {v["attempt_id"]: v for v in verified}
        rows = [by_id[a] for a in acts["attempt_ids"]]
        y = np.array([int(r["status"] == "failed") for r in rows])
        groups = np.array([r["problem_id"] for r in rows])

        report["signal"] = {
            key: signal_check(acts[key], y, groups) for key in acts.files if key != "attempt_ids"
        }
        lp = {s["attempt_id"]: s for s in read_jsonl(d / f"{args.model}_logprobs.jsonl")}
        report["baseline"] = baseline_check(y, [lp[a] for a in acts["attempt_ids"]])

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
