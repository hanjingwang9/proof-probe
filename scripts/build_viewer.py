"""Proof viewer, step 3: assemble the viewer's data (and a standalone copy of the page).

Reads outputs/llama_viewer/ (viewer_prep.py, viewer_tokens.py) and the main Llama run, and writes
- viewer/viewer_data.json: demo problems and attempts with per-token values, the SAE features, and
  every attempt's out-of-fold probe score and model confidence for the overview map;
- viewer/proof_viewer.html: the local app. A complete page with the data built in; open it by
  double-clicking (no server or internet needed; fonts fall back to system fonts offline).

    python scripts/build_viewer.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from proofprobe.io import read_jsonl  # noqa: E402
from proofprobe.tokens import token_texts  # noqa: E402
from proofprobe.report import _auroc, _logreg, _out_of_fold, _per_problem_aurocs, load_results  # noqa: E402

RUN, MODEL = "llama_main", "llama"
d, v, out = Path("outputs") / RUN, Path("outputs") / "llama_viewer", Path("viewer")
meta = json.loads((v / "viewer_meta.json").read_text())


# every verified/failed attempt: out-of-fold probe score (as in the report) and confidence
ver = {r["attempt_id"]: r for r in load_results(d, MODEL)[0] if r["status"] in ("verified", "failed")}
acts = np.load(d / f"{MODEL}_activations.npz")
idx = [i for i, a in enumerate(acts["attempt_ids"]) if a in ver]
ids = [str(acts["attempt_ids"][i]) for i in idx]
y = np.array([int(ver[a]["status"] == "failed") for a in ids])
g = np.array([ver[a]["problem_id"] for a in ids])
oof = _out_of_fold(acts[f"mean_L{meta['layer']}"][idx].astype(np.float32), y, g, _logreg(meta["C"]))
conf = {r["attempt_id"]: r["mean_logprob"] for r in read_jsonl(d / f"{MODEL}_logprobs.jsonl")}
c = np.array([conf[a] for a in ids])
demo_problems = meta["clear_problems"] + meta["probe_wrong_problems"]
demo_set = set(demo_problems)
points = [{"id": a, "p": ver[a]["problem_id"], "s": round(float(s), 2), "c": round(float(cc), 3),
           "f": int(yy), "demo": ver[a]["problem_id"] in demo_set} for a, s, cc, yy in zip(ids, oof, c, y)]
summary = {"n_attempts": len(ids), "n_problems": len(set(g)), "fail_rate": round(float(y.mean()), 3),
           "probe_auroc": round(float(_auroc(y, oof)), 3),
           "probe_within": round(float(np.mean(list(_per_problem_aurocs(y, oof, g).values()))), 3),
           "conf_auroc": round(float(_auroc(y, -c)), 3),
           "conf_within": round(float(np.mean(list(_per_problem_aurocs(y, -c, g).values()))), 3)}

# demo attempts with per-token values
programs = {p["problem_id"]: p for p in read_jsonl(d / "problems.jsonl")}
attempts = {}
for r in read_jsonl(v / "viewer_tokens.jsonl"):
    a = ver[r["attempt_id"]]
    attempts[r["attempt_id"]] = {
        "problem": r["problem_id"], "status": a["status"], "reasons": sorted(set(a["reasons"])),
        "score": round(float(np.mean(r["probe"])), 2), "conf": round(float(np.mean(r["logprob"])), 3),
        "text": token_texts(r["tokens"]), "probe": [round(x, 1) for x in r["probe"]],
        "lp": [round(x, 2) for x in r["logprob"]], "sae": r["sae"]}
wrong_ex = {e["attempt_id"]: e["kind"] for e in meta["probe_wrong_examples"]}
problems = []
for p in demo_problems:
    mine = sorted((k for k in attempts if attempts[k]["problem"] == p), key=lambda k: -attempts[k]["score"])
    yy = np.array([attempts[k]["status"] == "failed" for k in mine], dtype=int)
    ss = np.array([attempts[k]["score"] for k in mine])
    first = next(ln for ln in programs[p]["hints_removed"].splitlines() if ln.strip() and not ln.strip().startswith("//"))
    problems.append({"id": p, "group": "clear" if p in meta["clear_problems"] else
                     ("missed" if any(wrong_ex.get(k) == "missed failure" for k in mine) else "false_alarm"),
                     "signature": first.strip(), "attempts": mine, "n_fail": int(yy.sum()), "n_pass": int(len(yy) - yy.sum()),
                     "within_auroc": round(float(_auroc(yy, ss)), 3) if 0 < yy.sum() < len(yy) else None,
                     "highlight": next((k for k in mine if k in wrong_ex), None)})
feat_max = {}
for a in attempts.values():
    for f, vals in a["sae"].items():
        feat_max[f] = max(feat_max.get(f, 0), max(x for _, x in vals))
features = [{**f, "max": round(feat_max.get(str(f["feature"]), 0), 2)} for f in meta["sae_features"]]
all_probe = np.concatenate([a["probe"] for a in attempts.values()])
data = {"summary": summary, "layer": meta["layer"], "problems": problems, "attempts": attempts, "features": features,
        "probe_scale": round(float(np.percentile(np.abs(all_probe), 95)), 1),
        "demo_probe_auroc": meta["probe_auroc_on_demo_attempts"], "demo_probe_auroc_clear": meta["probe_auroc_on_clear_problems"],
        "points": points}
out.mkdir(exist_ok=True)
js = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
(out / "viewer_data.json").write_text(js)
page = (out / "index.html").read_text()
assert "<!--DATA-->" in page and "<header>" in page
# The artifact host wraps index.html in a document skeleton; the local app needs its own.
head, body = page[:page.index("<header>")], page[page.index("<header>"):]
reset = ("<style>html{-webkit-text-size-adjust:100%}body{margin:0;font-size:14px}img{max-width:100%}"
         "[hidden]{display:none!important}</style>")
inline = "<script>window.VIEWER_DATA=" + js.replace("</", "<\\/") + ";</script>"
(out / "proof_viewer.html").write_text(
    '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
    + reset + "\n" + head + "</head>\n<body>\n" + body.replace("<!--DATA-->", inline) + "\n</body>\n</html>\n")
print(json.dumps(summary), f"\n{len(problems)} problems, {len(attempts)} attempts, {len(points)} map points, "
      f"{len(js) / 1e6:.2f} MB; probe colour scale ±{data['probe_scale']}")
for p in problems:
    print(f"  {p['id']} {p['group']:11} {p['n_pass']}✓ {p['n_fail']}✗ within {p['within_auroc']}  {p['signature'][:60]}")
