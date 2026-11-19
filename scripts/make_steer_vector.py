"""Build the steering direction and the held-out problem set for the steering experiment.

Direction: mean over a training half of the mixed problems (problems with both passing and
failing attempts) of mean(failing) - mean(passing), on mean-pooled activations at one layer.
Within-problem differences, so the direction isn't "which problem is this".
The split is by an MD5 hash of the problem id (deterministic, no seed to choose).

    python scripts/make_steer_vector.py llama_main llama 15 llama_steer
Writes outputs/<out_run>/{wrong_proof_vector_L<layer>.npy, problems.jsonl (test half), steer_split.json}.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofprobe.report import load_results  # noqa: E402

src, model, layer, dst = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
d, out = Path("outputs") / src, Path("outputs") / dst
rows, _ = load_results(d, model)
status = {r["attempt_id"]: r["status"] for r in rows if r["status"] in ("verified", "failed")}
acts = np.load(d / f"{model}_activations.npz")
X = acts[f"mean_L{layer}"].astype(np.float32)

by = {}
for i, a in enumerate(acts["attempt_ids"]):
    if a in status:
        by.setdefault(a.rsplit("_", 1)[0], []).append((i, status[a]))
mixed = sorted(p for p, v in by.items() if {"verified", "failed"} <= {s for _, s in v})
half = lambda p: int(hashlib.md5(p.encode()).hexdigest(), 16) % 2  # noqa: E731
train, test = [p for p in mixed if half(p) == 0], [p for p in mixed if half(p) == 1]


def idx(p, s):
    return [i for i, st in by[p] if st == s]


v = np.mean([X[idx(p, "failed")].mean(0) - X[idx(p, "verified")].mean(0) for p in train], axis=0)
u = v / np.linalg.norm(v)
held_out = np.mean([np.mean([X[a] @ u > X[b] @ u for a in idx(p, "failed") for b in idx(p, "verified")]) for p in test])
print(f"mixed {len(mixed)}: train {len(train)}, test {len(test)}; ||v|| = {np.linalg.norm(v):.3f}; "
      f"held-out within-problem AUROC of the projection {held_out:.3f}")

out.mkdir(parents=True, exist_ok=True)
np.save(out / f"wrong_proof_vector_L{layer}.npy", v)
problems = {json.loads(line)["problem_id"]: line for line in open(d / "problems.jsonl")}
(out / "problems.jsonl").write_text("".join(problems[p] for p in test))
(out / "steer_split.json").write_text(json.dumps(
    {"source_run": src, "layer": layer, "train_problems": train, "test_problems": test,
     "vector_norm": float(np.linalg.norm(v)), "held_out_auroc": float(held_out)}, indent=1))
