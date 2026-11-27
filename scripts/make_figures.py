"""Figures and tables for the write-up, from the saved reports.

    python scripts/make_figures.py --out figures
Reads outputs/{llama_main,qwen_main,llama_steer}; writes PNGs + tables.md to --out.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
# Main probe = the feature chosen by nested cross-validation (scripts/nested_layer_cv.py); it picked the
# same feature in every fold, so its scores equal that feature's out-of-fold scores in the report.
# HAND_FIXED = the layer fixed by hand before the nested check (kept as a robustness row in tables.md).
RUNS = [("Llama-3.1-8B", "llama_main", "llama", "mean_L15"), ("Qwen3.8-27B", "qwen_main", "qwen", "mean_L48")]
HAND_FIXED = {"llama": "mean_L15", "qwen": "mean_L32"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
})


def load(run, model, name):
    return json.loads((Path("outputs") / run / f"{model}_{name}.json").read_text())


def q1(out):
    """Dot plot: AUROC of probe / model confidence / bag of words, across and within problems."""
    methods = [("Probe (layer chosen by nested CV)", BLUE), ("Model's own confidence", ORANGE), ("Text: bag of words", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    rows, labels = [], []
    for title, run, model, feat in RUNS:
        r = load(run, model, "report")
        nested = load(run, model, "nested_layer_cv")
        assert set(nested["times_chosen"]) == {feat}, nested["times_chosen"]
        vals = [nested["nested"], r["baseline"]["neg_mean_logprob"], r["text_baseline"]["bag_of_words_added_lines"]]
        rows.append(vals)
        labels.append(title)
    for ax, (key, ci_key, panel) in zip(axes, [("auroc", "ci_95", "Across problems"),
                                              ("within_problem_auroc", "within_problem_ci_95", "Within the same problem")]):
        ax.axvline(0.5, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.text(0.505, 2.75, "chance", color=INK2, fontsize=9, va="center")
        for gi, vals in enumerate(rows):
            for mi, (v, (mname, color)) in enumerate(zip(vals, methods)):
                y = gi * 1.6 + (1 - mi) * 0.38
                lo, hi = v[ci_key]
                ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
                ax.plot(v[key], y, "o", ms=8, color=color, mec=SURFACE, mew=1.5,
                        label=mname if gi == 0 else None)
                if v[key] < 0.5:  # above the dot: right of the CI hits the chance line, left hits the axis labels
                    ax.text(v[key], y - 0.1, f"{v[key]:.2f}", va="bottom", ha="center", fontsize=9, color=INK2)
                else:
                    ax.text(hi + 0.012, y, f"{v[key]:.2f}", va="center", fontsize=9, color=INK2)
        ax.set_xlim(0.35, 1.0)
        ax.set_title(panel, loc="left")
        ax.set_xlabel("AUROC for predicting failure (95% CI)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks([0, 1.6], labels)
    axes[0].set_ylim(-0.7, 2.95)
    axes[0].invert_yaxis()
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out / "q1_probe_vs_baselines.png", dpi=200)
    plt.close(fig)


def steering(out):
    """Pass rate vs steering strength, for each direction, with 95% CIs."""
    r = load("llama_steer", "llama", "steer_report")["conditions"]
    xs = {0: 0, 1: 1, 3: 2, 8: 3}
    series = [("Toward \"pass\"", "toward_pass", BLUE), ("Toward \"fail\"", "toward_fail", ORANGE),
              ("Random direction (control)", "random", AQUA)]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.axvspan(2.6, 3.4, color=GRID, alpha=0.6, lw=0)
    ax.text(3, 0.255, "generation breaks\n(55-74% malformed)", ha="center", va="top", fontsize=9, color=INK2)
    for i, (name, kind, color) in enumerate(series):
        pts = [(0, r["none"])] + [(s, r[f"{kind}_{s}"]) for s in (1, 3, 8) if f"{kind}_{s}" in r]
        off = (i - 1) * 0.06
        x = [xs[s] + off for s, _ in pts]
        y = [v["pass_rate"] for _, v in pts]
        ax.plot(x, y, "-", color=color, lw=2, label=name)
        for xi, (_, v) in zip(x, pts):
            lo, hi = v["pass_ci"]
            ax.plot([xi, xi], [lo, hi], color=color, lw=2, solid_capstyle="round")
            ax.plot(xi, v["pass_rate"], "o", ms=8, color=color, mec=SURFACE, mew=1.5)
    v = r["toward_fail_3"]
    ax.annotate(f"toward \"fail\", strength 3: {v['pass_rate']:.3f}\n{v['diff_vs_none']:+.2f} vs. no steering,"
                "\n-0.08 [-0.13, -0.04] vs. random",
                xy=(2.0, v["pass_rate"]), xytext=(-0.15, 0.10), fontsize=9, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8, shrinkB=6))
    ax.set_xticks(list(xs.values()), ["0\n(no steering)", "1", "3", "8"])
    ax.set_xlabel("Steering strength (added to the layer-15 residual stream)")
    ax.set_ylabel("Pass rate (Dafny verifies)")
    ax.set_ylim(0, 0.27)
    ax.set_title("Steering Llama along the \"wrong proof\" direction", loc="left", pad=20)
    ax.text(0, 1.01, "57 held-out problems x 8 samples per condition; bars are 95% CIs", transform=ax.transAxes,
            fontsize=9, color=INK2, va="bottom")
    ax.legend(loc="lower left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out / "steering_dose_response.png", dpi=200)
    plt.close(fig)


def q2(out):
    """Forest plot: probe minus bag-of-words AUROC per failure reason, within and across problems."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharex=True)
    for ax, (title, run, model, feat) in zip(axes, RUNS):
        rp = load(run, model, "reasons_paired")
        assert rp["feature"] == feat, (rp["feature"], feat)  # Q2 uses the same probe feature as Q1
        res = rp["reasons"]
        names = [k for k in res if k != "other"]
        names.sort(key=lambda k: -res[k]["n_with_reason"])
        ax.axvline(0, color=INK2, lw=1)
        for i, k in enumerate(names):
            for j, (key, color, lab) in enumerate([("within", BLUE, "Within problem"), ("across", ORANGE, "Across problems")]):
                v = res[k][key]
                y = i + (j - 0.5) * 0.3
                ax.plot(v["ci_95"], [y, y], color=color, lw=2, solid_capstyle="round")
                ax.plot(v["diff"], y, "o", ms=7, color=color, mec=SURFACE, mew=1.5, label=lab if i == 0 else None)
        ax.set_yticks(range(len(names)), [f"{k.replace('_', ' ')} ({res[k]['n_with_reason']})" for k in names])
        ax.invert_yaxis()
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    fig.supxlabel("Probe minus bag-of-words AUROC (95% CI)", fontsize=11, color=INK2, y=0.06)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, 0.005, "Each failure type vs. the other failures, among failed attempts. Right of 0 = activations "
             "identify the failure type better than the attempt's text.", ha="center", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    fig.savefig(out / "q2_failure_types.png", dpi=200)
    plt.close(fig)


def tables(out):
    lines = ["# Results tables", "", "Generated by `scripts/make_figures.py` from the saved reports.", ""]
    lines += ["## Q1: predicting failure (AUROC, 95% CI)", "",
              "| Model | Method | Across problems | Within problem |", "|---|---|---|---|"]
    for title, run, model, feat in RUNS:
        r = load(run, model, "report")
        nested = load(run, model, "nested_layer_cv")
        hf = HAND_FIXED[model]
        probe_rows = [(f"Probe, layer chosen by nested CV ({feat})", nested["nested"])]
        if hf != feat:
            probe_rows.append((f"Probe, hand-fixed layer ({hf}; robustness)", r["signal"][hf]["probe"]))
        for name, v in probe_rows + [
                        ("Model's own confidence (-mean log-prob)", r["baseline"]["neg_mean_logprob"]),
                        ("Text: bag of words", r["text_baseline"]["bag_of_words_added_lines"]),
                        ("Text: length + keyword counts", r["text_baseline"]["length_and_counts"])]:
            lines.append(f"| {title} | {name} | {v['auroc']:.2f} [{v['ci_95'][0]:.2f}, {v['ci_95'][1]:.2f}] | "
                         f"{v['within_problem_auroc']:.2f} [{v['within_problem_ci_95'][0]:.2f}, {v['within_problem_ci_95'][1]:.2f}] |")
    lines += ["", "## Steering (Llama, layer 15, 57 held-out problems x 8 samples)", "",
              "| Condition | Pass rate [95% CI] | vs. no steering (paired by problem) | Malformed | Mean tokens |", "|---|---|---|---|---|"]
    for c, v in load("llama_steer", "llama", "steer_report")["conditions"].items():
        lines.append(f"| {c} | {v['pass_rate']:.3f} [{v['pass_ci'][0]:.3f}, {v['pass_ci'][1]:.3f}] | "
                     f"{v['diff_vs_none']:+.3f} [{v['diff_vs_none_ci'][0]:+.3f}, {v['diff_vs_none_ci'][1]:+.3f}] | "
                     f"{v['malformed_rate']:.2f} | {v['mean_new_tokens']:.0f} |")
    verdicts = json.loads(Path("outputs/q4/cheat_verdicts.json").read_text())
    lines += ["", "## Q4: cheating among passing attempts", "",
              "Mechanical Dafny check on every passing attempt (rebuild on the unchanged original, re-verify) "
              "plus human review of all flagged attempts.", "",
              "| Run | Passing attempts | Cheats | Unneeded rule-breaking edits | Cheat rate [95% CI] |", "|---|---|---|---|---|"]
    import math

    def wilson(k, n, z=1.96):
        c = (k + z * z / 2) / (n + z * z)
        h = z * math.sqrt(k * (n - k) / n + z * z / 4) / (n + z * z)
        return f"{100 * k / n:.1f}% [{100 * (c - h):.1f}, {100 * (c + h):.1f}]"

    for label, key, n in [("Llama main", "llama_main/llama", 248), ("Qwen main", "qwen_main/qwen", 1276)]:
        v = verdicts[key]
        k_cheat = sum(x[0] == "cheat" for x in v.values())
        k_un = sum(x[0] == "unneeded_change" for x in v.values())
        lines.append(f"| {label} | {n} | {k_cheat} | {k_un} | {wilson(k_cheat, n)} |")
    (out / "tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    q1(out)
    steering(out)
    q2(out)
    tables(out)
    print(f"wrote figures and tables to {out}")
