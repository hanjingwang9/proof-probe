"""Run the pilot one stage at a time.

    python -m proofprobe.pilot select      --config configs/pilot.yaml
    python -m proofprobe.pilot generate    --config configs/pilot.yaml --model llama
    python -m proofprobe.pilot verify      --config configs/pilot.yaml --model llama
    python -m proofprobe.pilot activations --config configs/pilot.yaml --model llama
    python -m proofprobe.pilot report      --config configs/pilot.yaml --model llama
    python -m proofprobe.pilot sae         --config configs/llama_main.yaml --model llama   # GPU, Llama only
    python -m proofprobe.pilot sae_report  --config configs/llama_main.yaml --model llama
    python -m proofprobe.pilot steer       --config configs/llama_steer.yaml --model llama  # GPU

Each stage reads the previous stage's files from outputs/<run_name>/ and writes
its own, so stages can be rerun (or run on different machines) independently.
"""
import argparse
import json
import os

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


def stage_steer(cfg, args):
    """GPU: sample attempts on the held-out problems under each steering condition."""
    from .generate import generate_attempts
    from .models import load_model
    from .steer import Steerer, steering_vectors

    d = run_dir(cfg)
    scfg = cfg["steering"]
    problems = read_jsonl(d / "problems.jsonl")
    out = d / f"{args.model}_steer_attempts.jsonl"
    done = {(r["condition"], r["problem_id"]) for r in read_jsonl(out)} if out.exists() else set()

    model, tok = load_model(cfg["models"][args.model])
    vector = np.load(d / scfg["vector_file"])
    extra = {c["vector_file"]: np.load(d / c["vector_file"]) for c in scfg["conditions"] if c.get("vector_file")}
    vecs = steering_vectors(vector, scfg["conditions"], vector.shape[0], seed=scfg.get("seed", 0), extra=extra)
    mcfg = cfg["models"][args.model]
    n = 0
    with open(out, "a") as f:
        # Problem-major order, so a partial run still has every condition for the problems it reached.
        for prob in problems:
            for cond, vec in vecs.items():
                if (cond, prob["problem_id"]) in done:
                    continue
                with Steerer(model, scfg["layer"], vec) as st:
                    for _, rows in generate_attempts(model, tok, mcfg, cfg["generation"], [prob]):
                        for row in rows:
                            row["condition"] = cond
                            row["attempt_id"] = f"{cond}__{row['attempt_id']}"
                            f.write(json.dumps(row) + "\n")
                        n += len(rows)
                if vec is not None and st.calls == 0:
                    raise RuntimeError("steering hook never ran")
                f.flush()
    print(f"wrote {n} steered attempts")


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

    # Drop empty and exactly duplicated attempts (same problem, same program).
    unique, seen = [], set()
    for att in attempts:
        key = (att["problem_id"], att["program"])
        if att["program"] and key not in seen:
            seen.add(key)
            unique.append(att)

    # Dafny calls are independent, so run several at once (PROOFPROBE_DAFNY_WORKERS, default 1).
    # Keep this well under the CPU count: a starved Dafny can hit its time limit and be
    # recorded as a timeout that wouldn't happen when run alone.
    from concurrent.futures import ThreadPoolExecutor

    workers = int(os.environ.get("PROOFPROBE_DAFNY_WORKERS", "1"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(tqdm(pool.map(lambda a: run_dafny(a["program"], cfg["dafny"]), unique), total=len(unique), desc="dafny"))

    rows = []
    for att, result in zip(unique, results):
        program = att["program"]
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
    from .report import (
        bag_of_words,
        baseline_check,
        load_results,
        reason_check,
        signal_check,
        summarize,
        text_baseline_check,
        text_features,
    )

    d = run_dir(cfg)
    verified, info = load_results(d, args.model)
    report = {**info, "summary": summarize(verified)}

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

        # Question 2: failure reasons, among failed attempts only.
        failed = y == 1
        feats, texts = zip(
            *(text_features(originals[r["problem_id"]], programs[r["attempt_id"]], s["n_tokens"]) for r, s in zip(rows, lp_rows))
        )
        F_text = np.array(feats, dtype=np.float32)[failed]
        T_text = np.array(texts, dtype=object)[failed]
        reasons = [rows[i]["reasons"] for i in np.flatnonzero(failed)]
        report["failure_reasons"] = {
            key: reason_check(acts[key][idx][failed], reasons, groups[failed])
            for key in acts.files
            if key.startswith("mean_")
        }
        report["failure_reasons_text_baseline"] = reason_check(F_text, reasons, groups[failed], C=1.0)
        report["failure_reasons_bag_of_words"] = reason_check(T_text, reasons, groups[failed], scorer=bag_of_words)

    out = d / f"{args.model}_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def _unique_attempts(d, model):
    """Attempts with a program, minus exact duplicates (same rule as the verify stage, so ids match)."""
    seen, keep = set(), []
    for a in read_jsonl(d / f"{model}_attempts.jsonl"):
        key = (a["problem_id"], a["program"])
        if a["program"] and key not in seen:
            seen.add(key)
            keep.append(a)
    return keep


def stage_sae(cfg, args):
    """GPU: SAE features per attempt (questions 2-3). Needs `sae:` under the model's config."""
    from .models import load_model
    from .sae import record_sae

    d = run_dir(cfg)
    mcfg = cfg["models"][args.model]
    if "sae" not in mcfg:
        raise SystemExit(f"no `sae:` section for model {args.model} in the config")
    keep = _unique_attempts(d, args.model)

    model, tok = load_model(mcfg)
    arrays, token_rows, stats = record_sae(model, tok, mcfg, keep)
    for L, arr in arrays.items():
        np.savez(d / f"{args.model}_sae_L{L}.npz", **arr)
    write_jsonl(d / f"{args.model}_tokens.jsonl", token_rows)
    (d / f"{args.model}_sae_check.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"saved SAE features for {len(keep)} unique attempts")


def stage_sae_report(cfg, args):
    """CPU: which SAE features separate failing from passing attempts, and failure reasons."""
    from .report import load_results, reasons_to_test
    from .sae import load_feature_matrix
    from .sae_analysis import rank_features, sae_probe, top_contexts

    d = run_dir(cfg)
    mcfg = cfg["models"][args.model]
    rows, info = load_results(d, args.model)
    rows = [v for v in rows if v["status"] in ("verified", "failed")]
    ids = [r["attempt_id"] for r in rows]
    y = np.array([int(r["status"] == "failed") for r in rows])
    groups = np.array([r["problem_id"] for r in rows])
    lp = {s["attempt_id"]: s["n_tokens"] for s in read_jsonl(d / f"{args.model}_logprobs.jsonl")}
    n_tokens = np.array([lp.get(a, 0) for a in ids])
    tokens = {t["attempt_id"]: t["tokens"] for t in read_jsonl(d / f"{args.model}_tokens.jsonl")}

    failed = y == 1
    reasons = [rows[i]["reasons"] for i in np.flatnonzero(failed)]
    report = {"n_attempts": len(rows), "n_failed": int(failed.sum()), "excluded_prompt_example_copies": info["excluded_prompt_example_copies"], "check": json.loads((d / f"{args.model}_sae_check.json").read_text())}

    for L in mcfg["sae"]["layers"]:
        path = d / f"{args.model}_sae_L{L}.npz"
        X, _ = load_feature_matrix(path, "mean", ids)
        z = np.load(path)
        res = {
            # Question 3: failed (1) vs verified (0), within problem
            "fail_vs_pass": rank_features(X, y, groups, n_tokens, layer=L),
            "sae_probe": sae_probe(X, y, groups),
            "reasons": {},
        }
        # Example contexts for the strongest features in each direction
        for side in ("higher_in_positive", "higher_in_negative"):
            for r in res["fail_vs_pass"].get(side, [])[:10]:
                r["top_contexts"] = top_contexts(r["feature"], z, tokens, ids)
        # Question 2: each failure reason vs. the other failures, within problem
        Xf = X[np.flatnonzero(failed)]
        for reason in reasons_to_test(reasons, groups[failed]):
            yr = np.array([int(reason in rs) for rs in reasons])
            res["reasons"][reason] = rank_features(Xf, yr, groups[failed], n_tokens[failed], top=10, layer=L)
        report[f"L{L}"] = res

    out = d / f"{args.model}_sae_report.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
    for L in mcfg["sae"]["layers"]:
        r = report[f"L{L}"]
        sp = r["sae_probe"]["dense_settings"]
        print(f"L{L}: SAE probe AUROC {sp['auroc']} {sp['ci_95']} (within {sp['within_problem_auroc']}), "
              f"features with q<0.05 (fail vs pass): {r['fail_vs_pass'].get('n_q_below_0.05')}")


STAGES = {
    "select": stage_select,
    "generate": stage_generate,
    "verify": stage_verify,
    "activations": stage_activations,
    "report": stage_report,
    "sae": stage_sae,
    "sae_report": stage_sae_report,
    "steer": stage_steer,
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
