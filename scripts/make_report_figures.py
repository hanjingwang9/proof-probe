"""Two more figures for the report and slides, in the style of make_figures.py.

- overview_map.png: every Llama attempt, out-of-fold probe score vs. the model's confidence
  (mean log-prob), coloured by Dafny's verdict (data: viewer/viewer_data.json, from build_viewer.py).
- steering_reasons.png: pass rate per condition in the per-failure-type steering run, with the
  paired difference vs. no steering (outputs/llama_steer_reasons/llama_steer_report.json).

    python scripts/make_report_figures.py --out ../project/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
})


def overview_map(out):
    d = json.loads(Path("viewer/viewer_data.json").read_text())
    pts, s = d["points"], d["summary"]
    c = np.array([p["c"] for p in pts]), np.array([p["s"] for p in pts]), np.array([p["f"] for p in pts])
    x, y, f = c
    lo_x, lo_y, hi_y = np.percentile(x, 0.5), np.percentile(y, 0.5), np.percentile(y, 99.5)
    x, y = np.clip(x, lo_x, 0), np.clip(y, lo_y, hi_y)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x[f == 1], y[f == 1], s=9, color=ORANGE, alpha=0.35, lw=0, label=f"Dafny: failed ({(f == 1).sum():,})")
    ax.scatter(x[f == 0], y[f == 0], s=12, color=BLUE, alpha=0.8, lw=0, label=f"Dafny: verified ({(f == 0).sum():,})")
    ax.axhline(0, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(lo_x + 0.01, 0.6, "probe: 50% likely to fail", fontsize=9, color=INK2)
    ax.set_xlabel("Model's confidence: mean log-probability per token  →  more confident")
    ax.set_ylabel("Probe score (out-of-fold)  →  expects failure")
    ax.set_title(f"Llama-3.1-8B: {s['n_attempts']:,} attempts on {s['n_problems']} problems\n"
                 f"AUROC across problems: probe {s['probe_auroc']:.2f}, model's confidence {s['conf_auroc']:.2f}", loc="left")
    leg = ax.legend(loc="lower left", frameon=True, fontsize=9.5, markerscale=1.6)
    leg.get_frame().set(facecolor=SURFACE, edgecolor=GRID, alpha=0.95)
    fig.tight_layout()
    fig.savefig(out / "overview_map.png", dpi=200)
    plt.close(fig)


def steering_reasons(out):
    r = json.loads(Path("outputs/llama_steer_reasons/llama_steer_report.json").read_text())["conditions"]
    names = [("none", "No steering"), ("random_3", "Random direction"), ("toward_fail_3", "General “wrong proof”"),
             ("postcondition_3", "Postcondition"), ("invariant_on_entry_3", "Invariant on entry"),
             ("invariant_not_maintained_3", "Invariant not maintained"), ("index_out_of_range_3", "Index out of range")]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (k, lab) in enumerate(names):
        v = r[k]
        col = INK2 if k in ("none", "random_3") else (ORANGE if k == "toward_fail_3" else AQUA)
        y = len(names) - 1 - i
        ax.plot(v["pass_ci"], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(v["pass_rate"], y, "o", ms=8, color=col, mec=SURFACE, mew=1.5)
        txt = "" if k == "none" else f"  {v['diff_vs_none']:+.2f} vs. none"
        ax.text(v["pass_ci"][1] + 0.006, y, f"{v['pass_rate']:.2f}{txt}", va="center", fontsize=9, color=INK2)
    ax.axvline(r["none"]["pass_rate"], color=INK2, lw=1, ls=(0, (3, 3)))
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([lab for _, lab in names][::-1])
    ax.set_xlim(0, 0.32)
    ax.set_xlabel("Pass rate (95% CI), 57 held-out problems × 8 samples")
    ax.set_title("One steering direction per failure type (layer 15, strength 3)", loc="left", fontsize=11)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out / "steering_reasons.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../project/figures")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    overview_map(out)
    steering_reasons(out)
    print("wrote", out / "overview_map.png", out / "steering_reasons.png")
