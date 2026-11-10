"""Sample several annotation attempts per problem."""
from tqdm import tqdm

from . import prompts
from .models import build_prompt


def generate_attempts(model, tok, mcfg, gcfg, problems):
    import torch

    rows = []
    for prob in tqdm(problems, desc="problems"):
        prompt = build_prompt(mcfg, tok, prob["hints_removed"])
        inputs = tok(prompt, return_tensors="pt", add_special_tokens=not mcfg.get("chat", False))
        inputs = inputs.to(model.device)
        n_prompt = inputs["input_ids"].shape[1]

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
                )
            for seq in out:
                reply = tok.decode(seq[n_prompt:], skip_special_tokens=True)
                program = prompts.extract_program(reply, base_prompt=not mcfg.get("chat", False))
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
                    }
                )
                sample_idx += 1
            remaining -= k
    return rows
