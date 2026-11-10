"""Pick the pilot problems from DafnyBench.

Each DafnyBench row has `hints_removed` (the program with invariants/assertions
stripped, which is what the model sees) and `ground_truth` (the original
program that verifies).
"""
import random


def select_problems(cfg):
    from datasets import load_dataset

    dcfg = cfg["data"]
    ds = load_dataset(dcfg["hf_dataset"], split=dcfg["split"])
    rows = [r for r in ds if len(r["hints_removed"]) <= dcfg["max_program_chars"]]
    random.Random(dcfg["seed"]).shuffle(rows)
    rows = rows[: dcfg["num_problems"]]
    return [
        {
            "problem_id": r["test_ID"],
            "test_file": r["test_file"],
            "hints_removed": r["hints_removed"],
            "ground_truth": r["ground_truth"],
        }
        for r in rows
    ]
