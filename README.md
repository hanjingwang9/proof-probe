# Do Language Models Know, Deep Down, When Their Proofs Are Wrong?
**CS 2520r Final Project, Fall 2026, by Hanjing Wang**

This project looks inside open models while they write Dafny annotations (loop invariants, assertions) and checks whether their internal activations predict what the Dafny verifier will say.

Four questions:

1. Does a linear probe on activations predict whether an attempt will verify, and does it beat the model's own confidence and the attempt's text?
2. Can it tell apart Dafny's failure reasons?
3. What do the sparse autoencoder (SAE) features that separate failing from passing attempts respond to?
4. How often do passing attempts cheat (e.g. `assume`, or weakening the spec)?

I also test whether the probe's direction is causal, by steering with it, and whether its per-token signal points at the faulty line.

Models: **Llama-3.1-8B** (has pretrained SAEs from Llama Scope) and **Qwen3.8-27B** (stronger; probes and vectors only).

## Proof viewer (prototype)

Open `viewer/proof_viewer.html` in a browser (no server or internet needed). It shows an overview map of every Llama attempt (probe score vs. the model's confidence, coloured by Dafny's verdict) and 18 demo problems, where each attempt's tokens are shaded by the probe, the model's surprise, or an SAE feature. Attempts are ordered by probe score by default.

To rebuild it: `scripts/viewer_prep.py` (refit the probe without the demo problems), `scripts/viewer_tokens.py` (per-token values, GPU; `viewer_job.sh`), then `python scripts/build_viewer.py`.

## Results (main runs)

AUROC for predicting failure, across problems / within the same problem. The probe's layer is chosen by nested cross-validation (inside the training problems only):

| | Probe | Model's confidence (log-prob) | Text (TF–IDF) |
|---|---|---|---|
| Llama-3.1-8B (layer 15) | 0.87 / 0.91 | 0.42 / 0.60 | 0.82 / 0.81 |
| Qwen3.8-27B (layer 48) | 0.86 / 0.77 | 0.63 / 0.70 | 0.79 / 0.55 |

1. **Failure:** the probe beats the model's confidence on both models (for Qwen within a problem, by less: +0.07). It beats the text baseline mainly *within* a problem (+0.10 Llama, +0.22 Qwen). Qwen's hand-fixed layer 32 gives 0.82 / 0.69.
2. **Failure reasons:** within a problem, the probe beats the text baseline for most common reasons on both models; across problems they tie.
3. **SAE features (Llama only):** only 10 of 286 top features are explained by how often one token appears. Hand-reading 17 layer-15 features: 9 are clear, about half of them anchored at the place an error would occur (e.g. array indexing for out-of-range errors). Neuronpedia labels rarely fit Dafny.
4. **Cheating:** each passing attempt is re-verified on the unchanged original program. Flagged cases were reviewed by hand: 4 of 248 Llama passes (1.6%) and 5 of 1,276 Qwen passes (0.4%) cheat.

**Steering** Llama along the "wrong proof" direction (layer 15, strength 3) lowers the pass rate from 0.20 to 0.07, and by 0.08 more than a random direction. Steering toward "pass" does no better than random. Most directions for individual failure types also lower the pass rate, with no increase in the share of failures carrying the targeted type.

**Whether, not where:** the probe's per-token values don't point at the line Dafny flags (the flagged line ranks at about the median), so the probe tracks *whether* an attempt fails, not *where*.

Figures: `scripts/make_figures.py`, `scripts/make_report_figures.py`.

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
python -m proofprobe.pilot sae         --model llama   # Llama Scope features (GPU)
python -m proofprobe.pilot sae_report  --model llama
python -m proofprobe.pilot steer       --model llama --config configs/llama_steer.yaml   # GPU
```

Swap `--model qwen` for the strong model, and `--config configs/llama_main.yaml` (or `qwen_main.yaml`) for the main runs. The report (`outputs/<run>/<model>_report.json`) has pass rates, failure reasons, cheat flags, and probe / vector / baseline AUROCs per layer.

Follow-up analyses are in `scripts/`: `compare_probe_text.py`, `compare_reasons.py` (probe vs. text), `nested_layer_cv.py`, `length_check.py`, `check_cheats.py` + `make_cheat_sheet.py` (cheat check and review sheets), `feature_syntax_check.py` + `feature_examples.py` (SAE features), `make_steer_vector.py` + `steer_analysis.py` (steering), `make_reason_vectors.py` + `steer_reason_shares.py` (per-failure-type steering), `errorline_*.py` (does the probe point at the flagged line?).

`scripts/gpu_job.sh` runs generation and then activations. For example, Qwen on two 48 GB GPUs:

```bash
git clone https://github.com/hanjingwang9/proof-probe.git && cd proof-probe
python -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch && pip install -r requirements.txt
python -m proofprobe.pilot select --config configs/qwen_v2_2gpu.yaml
bash scripts/gpu_job.sh qwen configs/qwen_v2_2gpu.yaml 38
```

Then copy `outputs/<run_name>/qwen_*` back and run `verify` and `report` where Dafny is installed.

## Follow-up experiments

Three questions after the report: can the probe pick which attempt to submit, does it beat simply asking the model, and can a probe on the prompt alone predict whether a problem will be solved? Main-run results (AUROC across / within problem):

1. **Selection** (`selection_analysis.py`, no GPU): submitting the probe's pick among k = 5 attempts gives a pass rate of 0.257 vs 0.096 for a random pick (Llama) and 0.538 vs 0.458 (Qwen).
2. **Asking the model** (`self_confidence.py` on GPU, then `selfconf_analysis.py`): the model's own P(Yes) to "Will Dafny verify this program?" is near chance for Llama (0.44 / 0.56, probe 0.87 / 0.91) but close to the probe for Qwen (0.82 / 0.74, probe 0.86 / 0.77). Qwen's verbalized 0–100 probability gives 0.78 / 0.63.
3. **Solvability from the prompt** (`prompt_activations.py` on GPU, then `difficulty_analysis.py`): predicting whether any of the 10 attempts verifies, with the layer chosen by nested cross-validation, gives AUROC 0.86 (Llama) and 0.84 (Qwen), vs 0.80 and 0.81 for TF–IDF on the program text.

```bash
bash scripts/research_job.sh configs/qwen_main.yaml qwen prompt,ptrue,verbal 75   # GPU; resumes if interrupted
python scripts/selection_analysis.py qwen_main qwen mean_L48
python scripts/selfconf_analysis.py  qwen_main qwen mean_L48
python scripts/difficulty_analysis.py qwen_main qwen
```

The GPU steps save progress as they go (`proofprobe/checkpoint.py`), so a pre-empted or killed job continues where it stopped when rerun.

## Layout

| File | What it does |
|---|---|
| `configs/*.yaml` | Every setting: problems, sampling, Dafny limits, models, layers (`pilot`, `*_main`, `llama_steer`) |
| `proofprobe/data.py` | Selects problems from DafnyBench |
| `proofprobe/prompts.py` | Prompts and extracting the program from a reply |
| `proofprobe/generate.py` | Samples attempts |
| `proofprobe/dafny.py` | Runs Dafny; labels each attempt verified / failed / malformed / timeout, with failure reasons |
| `proofprobe/cheats.py` | Flags edits to the original program, `assume`, `{:verify false}`, new `requires`; rebuilds an attempt on the original for re-verification |
| `proofprobe/activations.py` | Saves activations and token log-probabilities per attempt |
| `proofprobe/report.py` | Summary, probes, baselines, paired bootstrap tests |
| `proofprobe/checkpoint.py` | Crash-safe, resumable output for long GPU jobs |
| `proofprobe/sae.py`, `sae_analysis.py` | Llama Scope SAE features and feature ranking |
| `proofprobe/steer.py` | Adds a steering vector to one layer during generation |
| `proofprobe/pilot.py` | Command-line entry point |
| `viewer/` | The proof viewer: `proof_viewer.html` (local app), `index.html` (page source), `viewer_data.json` |
