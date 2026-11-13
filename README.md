# proof-probe

Do language models know when their proofs are wrong? This project looks inside open models while they write Dafny annotations (loop invariants, assertions) and checks whether their internal activations predict what the Dafny verifier will say. CS 2520r final project, Fall 2026.

The four questions, from the proposal:

1. Can a linear probe, or a simple "wrong proof" vector, predict whether an attempt will verify, and does it beat the model's own token probabilities?
2. Dafny reports *why* a proof fails. Can a probe tell the reasons apart, and do any SAE features line up with them?
3. Which SAE features are most active on failing attempts? (exploratory)
4. When an attempt passes by cheating (e.g. `assume`, or weakening the spec), can a probe detect it?

Models: **Llama-3.1-8B** (has pretrained SAEs from Llama Scope) and **Qwen3.8-27B** (stronger; probes and vectors only).

## Current stage: pilot

About 50 DafnyBench problems with 10 attempts each. The pilot answers:

- Are pass rates in a usable range? We need problems the model solves *sometimes* (roughly 20–80% of attempts), so passing and failing attempts can be compared on the same problem. If not, consider switching to Lean (miniF2F).
- How often do passing attempts look like cheating?
- Is there any signal at all (probe / vector AUROC vs. the log-probability baseline)?

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Dafny needs .NET 8 and the Z3 solver. The easiest route is a release zip from [github.com/dafny-lang/dafny/releases](https://github.com/dafny-lang/dafny/releases), which bundles Z3. (`dotnet tool install --global dafny` does *not* include Z3.) Set `dafny.binary` in the config if `dafny` isn't on your PATH, then run `python -m pytest`: the last test verifies a small program with your Dafny install.

Llama-3.1-8B is a gated model: accept the license on Hugging Face, then `huggingface-cli login`.

**GPU:** Llama-3.1-8B needs about 16 GB of GPU memory in bfloat16. Qwen3.8-27B needs about 55 GB: one 80 GB GPU (A100/H100), or two 40–48 GB GPUs (the model is split across them automatically).

## Running the pilot

Each stage writes to `outputs/pilot/` and can be rerun on its own. Generation and activations need a GPU; selection, verification and the report don't.

```bash
python -m proofprobe.pilot select      # pick problems
python -m proofprobe.pilot generate    --model llama
python -m proofprobe.pilot verify      --model llama   # runs Dafny, labels reasons and cheat flags
python -m proofprobe.pilot activations --model llama
python -m proofprobe.pilot report      --model llama
```

Swap `--model qwen` for the strong model. The report (`outputs/pilot/<model>_report.json`) has pass rates, failure reasons, cheat flags, and probe / vector / baseline AUROCs per layer.


`scripts/gpu_job.sh` runs generation and then activations. For example, Qwen on two 48 GB GPUs:

```bash
git clone <repo> && cd proof-probe
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch && pip install -r requirements.txt
python -m proofprobe.pilot select --config configs/qwen_v2_2gpu.yaml
bash scripts/gpu_job.sh qwen configs/qwen_v2_2gpu.yaml 38
```

Then copy `outputs/<run_name>/qwen_*` back and run `verify` and `report` where Dafny is installed.


## Layout

| File | What it does |
|---|---|
| `configs/pilot.yaml` | Every setting: problems, sampling, Dafny limits, models, layers |
| `proofprobe/data.py` | Selects problems from DafnyBench |
| `proofprobe/prompts.py` | Prompts and extracting the program from a reply |
| `proofprobe/generate.py` | Samples attempts |
| `proofprobe/dafny.py` | Runs Dafny; labels each attempt verified / failed / malformed / timeout, with failure reasons |
| `proofprobe/cheats.py` | Flags attempts that edit the original program or add `assume`, `{:verify false}` or new `requires` |
| `proofprobe/activations.py` | Saves activations and token log-probabilities per attempt |
| `proofprobe/report.py` | Pilot summary and first signal check |
| `proofprobe/pilot.py` | Command-line entry point |

## Not built yet

- SAE analysis (questions 2–3), using Llama Scope
- Steering with the "wrong proof" vector
- Per-token activations and the interactive proof viewer
- An exact check of spec weakening using Dafny (the pilot uses syntactic checks)
