"""Sample several annotation attempts per problem."""
import time

from tqdm import tqdm

from . import prompts
from .models import build_prompt


def generate_attempts(model, tok, mcfg, gcfg, problems):
    """Yield (problem_id, rows) one problem at a time, so callers can save as they go."""
    import torch

    base = not mcfg.get("chat", False)
    # The base-model prompt opens a ```dafny fence, so the program ends at the next fence.
    # Without this the model keeps writing until max_new_tokens on every attempt.
    stop = {"stop_strings": ["```"], "tokenizer": tok} if base else {}

    for prob in tqdm(problems, desc="problems"):
        t0 = time.time()
        prompt = build_prompt(mcfg, tok, prob["hints_removed"])
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=base)
        inputs = inputs.to(model.device)
        n_prompt = inputs["input_ids"].shape[1]

        rows = []
        sample_idx = 0
        remaining = gcfg["samples_per_problem"]
        while remaining > 0:
            k = min(gcfg["batch_size"], remaining)
            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=gcfg["temperature"],
                    top_p=gcfg["top_p"],
                    max_new_tokens=gcfg["max_new_tokens"],
                    num_return_sequences=k,
                    pad_token_id=tok.pad_token_id,
                    **stop,
                )
            for seq in out:
                reply = tok.decode(seq[n_prompt:], skip_special_tokens=True)
                program = prompts.extract_program(reply, base_prompt=base)
                # What the model actually wrote, up to the end of the program. Activations
                # are recorded on this, so they match the model's real generation context.
                end = reply.find(program) + len(program) if program and program in reply else 0
                rows.append(
                    {
                        "attempt_id": f"{prob['problem_id']}_{sample_idx:02d}",
                        "problem_id": prob["problem_id"],
                        "prompt": prompt,
                        "reply": reply,
                        "completion": reply[:end] if end else program,
                        "program": program,
                        "n_new_tokens": int((seq[n_prompt:] != tok.pad_token_id).sum()),
                    }
                )
                sample_idx += 1
            remaining -= k
        tqdm.write(f"problem {prob['problem_id']}: {len(rows)} attempts in {time.time() - t0:.0f}s")
        yield prob["problem_id"], rows
