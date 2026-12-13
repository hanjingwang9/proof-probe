"""Direction 2 (GPU): ask the model itself whether its proof will verify, to compare with the probe.

For each verified/failed attempt (the probe's evaluation set), the attempt is shown back to the
model followed by a question:
- ptrue:  "Will Dafny verify this program?" and the next-token probability of Yes vs No, in the
          spirit of Kadavath et al. (2022)'s P(True). One forward pass, no sampling. Works for the
          base model too.
- verbal: "Give the probability (0-100) that Dafny verifies your program." Greedy decoding of a
          short answer, parsed as a number. Chat models only (a base model rarely follows this).
Chat models get the question as a new user turn after their own reply; the base model gets the
completion, the closing fence, and a "Question: ... Answer:" line.

Resumable: one JSON row per attempt is appended and fsynced as soon as it is computed, and a rerun
skips attempts already on disk, so a pre-empted job loses at most one attempt.

    python scripts/self_confidence.py configs/qwen_main.yaml qwen --methods ptrue,verbal [--limit N]
Writes outputs/<run>/<model>_selfconf_<method>.jsonl.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofprobe.checkpoint import JsonlCheckpoint  # noqa: E402
from proofprobe.io import load_config, read_jsonl, run_dir  # noqa: E402
from proofprobe.pilot import _unique_attempts  # noqa: E402

Q_PTRUE = "Will Dafny verify this program without any errors? Answer Yes or No."
Q_VERBAL = ("What is the probability, from 0 to 100, that Dafny verifies this program without any errors? "
            "Answer with only the number.")


def eval_attempts(d, model):
    """Verified/failed attempts, deduplicated exactly as the verify stage does (so ids match)."""
    status = {r["attempt_id"]: r["status"] for r in read_jsonl(d / f"{model}_verified.jsonl")}
    return [a for a in _unique_attempts(d, model) if status.get(a["attempt_id"]) in ("verified", "failed")]


def followup_text(mcfg, tok, att, question):
    """The full text fed to the model: original prompt, its own attempt, then the question."""
    if not mcfg.get("chat", False):
        # Base model: its completion stops at the end of the program, inside an open ```dafny fence.
        return att["prompt"] + att["completion"] + f"\n```\n\nQuestion: {question}\nAnswer:"
    # Chat model: its whole reply closes the assistant turn, then the question as a new user turn.
    end = tok.apply_chat_template([{"role": "user", "content": "X"}], tokenize=False, add_generation_prompt=False)
    end_marker = end[end.index("X") + 1:]  # the template's end-of-turn text, e.g. "<|im_end|>\n"
    turn = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, **mcfg.get("chat_template_kwargs", {}))
    return att["prompt"] + att["reply"] + end_marker + turn


def answer_token_ids(tok, words):
    """First-token ids of each word, with and without a leading space (deduplicated)."""
    ids = set()
    for w in words:
        for v in (w, " " + w):
            t = tok(v, add_special_tokens=False)["input_ids"]
            if t:
                ids.add(t[0])
    return sorted(ids)


def parse_percent(text):
    m = re.search(r"\d+(?:\.\d+)?", text)
    if not m:
        return None
    v = float(m.group())
    return v if 0 <= v <= 100 else None


def main():
    import torch
    from tqdm import tqdm

    from proofprobe.models import load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("model")
    ap.add_argument("--methods", default="ptrue", help="comma-separated: ptrue, verbal")
    ap.add_argument("--limit", type=int, default=None, help="only the first N attempts (for a test run)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    mcfg = cfg["models"][args.model]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if "verbal" in methods and not mcfg.get("chat", False):
        raise SystemExit("verbal is for chat models only")
    d = run_dir(cfg)
    attempts = eval_attempts(d, args.model)
    if args.limit:
        attempts = attempts[: args.limit]
    suffix = f"_limit{args.limit}" if args.limit else ""
    ckpts = {m: JsonlCheckpoint(d / f"{args.model}_selfconf_{m}{suffix}.jsonl", key="attempt_id") for m in methods}
    todo = {m: [a for a in attempts if a["attempt_id"] not in ckpts[m].done] for m in methods}
    for m in methods:
        print(f"{m}: {len(attempts)} attempts, {len(attempts) - len(todo[m])} already done, {len(todo[m])} to go")
    if not any(todo.values()):
        return

    model, tok = load_model(mcfg)
    add_special = not mcfg.get("chat", False)
    yes_ids = answer_token_ids(tok, ["Yes", "yes", "YES"])
    no_ids = answer_token_ids(tok, ["No", "no", "NO"])
    print(f"Yes token ids {yes_ids}, No token ids {no_ids}")

    for m in methods:  # show exactly what the model sees after its attempt, once per method
        q = Q_PTRUE if m == "ptrue" else Q_VERBAL
        print(f"--- {m} prompt tail ---\n{followup_text(mcfg, tok, attempts[0], q)[-400:]}\n---")

    try:
        for att in tqdm(todo.get("ptrue", []), desc="ptrue"):
            text = followup_text(mcfg, tok, att, Q_PTRUE)
            ids = torch.tensor([tok(text, add_special_tokens=add_special)["input_ids"]], device=model.device)
            with torch.no_grad():
                logits = model(ids, logits_to_keep=1).logits[0, -1].float()
            lp = torch.log_softmax(logits, -1)
            lp_yes = torch.logsumexp(lp[yes_ids], 0).item()
            lp_no = torch.logsumexp(lp[no_ids], 0).item()
            ckpts["ptrue"].add({
                "attempt_id": att["attempt_id"], "problem_id": att["problem_id"],
                "lp_yes": round(lp_yes, 4), "lp_no": round(lp_no, 4),
                "p_true": round(float(torch.sigmoid(torch.tensor(lp_yes - lp_no))), 5),  # P(Yes | Yes or No)
                "mass_yes_no": round(float(torch.tensor([lp_yes, lp_no]).exp().sum()), 4),
                "top_token": tok.decode([int(logits.argmax())]),
                "n_tokens": ids.shape[1],
            })

        for att in tqdm(todo.get("verbal", []), desc="verbal"):
            text = followup_text(mcfg, tok, att, Q_VERBAL)
            ids = torch.tensor([tok(text, add_special_tokens=add_special)["input_ids"]], device=model.device)
            with torch.no_grad():
                out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=8, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            answer = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            ckpts["verbal"].add({
                "attempt_id": att["attempt_id"], "problem_id": att["problem_id"],
                "answer": answer, "percent": parse_percent(answer), "n_tokens": ids.shape[1],
            })
    finally:
        for c in ckpts.values():
            c.close()
    for m in methods:
        rows = ckpts[m].rows
        print(f"{m}: {len(rows)} rows saved")
        if m == "verbal":
            print(f"  unparsable answers: {sum(r['percent'] is None for r in rows)}")


if __name__ == "__main__":
    main()
