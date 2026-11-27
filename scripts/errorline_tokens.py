"""Error-line check, step 2 (GPU): per-token probe values and log-probs for every failing attempt.

Each attempt is scored with the probe from its own fold (errorline_prep.py), so no attempt is
scored by a probe that saw its problem. Uses viewer_tokens.token_values (no SAE features).

    python scripts/errorline_tokens.py configs/llama_main.yaml
Writes outputs/llama_errorline/errorline_tokens.jsonl.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from proofprobe.io import load_config, read_jsonl, write_jsonl  # noqa: E402
from viewer_tokens import token_values  # noqa: E402

D = Path("outputs") / "llama_errorline"


def main():
    from proofprobe.models import load_model

    mcfg = load_config(sys.argv[1])["models"]["llama"]
    pz = np.load(D / "errorline_probes_L15.npz")
    attempts = read_jsonl(D / "errorline_attempts.jsonl")
    model, tok = load_model(mcfg)
    rows = []
    for k in range(len(pz["W"])):
        mine = [a for a in attempts if a["fold"] == k]
        print(f"fold {k}: {len(mine)} attempts", flush=True)
        r, _ = token_values(model, tok, mcfg, mine, pz["W"][k], float(pz["B"][k]), int(pz["layer"]))
        rows += [{"attempt_id": x["attempt_id"], "tokens": x["tokens"], "probe": x["probe"], "logprob": x["logprob"]} for x in r]
    write_jsonl(D / "errorline_tokens.jsonl", rows)
    print(f"wrote per-token values for {len(rows)} attempts")


if __name__ == "__main__":
    main()
