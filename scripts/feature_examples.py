"""Question 3, cheap interpretation: Neuronpedia labels + top Dafny examples for a few SAE features.

Picks, at one layer, the top fail-vs-pass features (both directions) and the top feature(s) for
each failure reason (from <model>_feature_syntax.json), fetches each feature's Neuronpedia
explanation (written from ordinary web text, so it may not match what the feature does in Dafny),
and writes an HTML sheet with the top-activating Dafny snippets for reading by hand.

    python scripts/feature_examples.py llama_main llama 15
Writes outputs/<run>/label_sheets/feature_examples_L<layer>.html and <model>_feature_examples_L<layer>.json.
"""
import html
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from proofprobe.io import read_jsonl  # noqa: E402
from proofprobe.report import load_results  # noqa: E402
from proofprobe.sae_analysis import detokenize  # noqa: E402

run, model, L = sys.argv[1], sys.argv[2], int(sys.argv[3])
N_FAIL, N_PASS, N_REASON, K, WIN = 5, 3, 2, 6, 30
d = Path("outputs") / run
syn = json.loads((d / f"{model}_feature_syntax.json").read_text())[f"L{L}"]
rows = {r["attempt_id"]: r for r in load_results(d, model)[0] if r["status"] in ("verified", "failed")}
tokens = {t["attempt_id"]: t["tokens"] for t in read_jsonl(d / f"{model}_tokens.jsonl")}
with np.load(d / f"{model}_sae_L{L}.npz") as f:
    z = {k: f[k] for k in f.files}

picks = []  # (group, feature record)
fvp = syn["fail_vs_pass"]
picks += [("higher in failing proofs", r) for r in [r for r in fvp if r["direction"] == "higher in failing"][:N_FAIL]]
picks += [("higher in passing proofs", r) for r in [r for r in fvp if r["direction"] == "higher in passing"][:N_PASS]]
for reason, rs in syn["reasons"].items():
    picks += [(f"failure type: {reason}", r) for r in rs[:N_REASON]]


def neuronpedia(feature):
    url = f"https://www.neuronpedia.org/api/feature/llama3.1-8b/{L}-llamascope-res-32k/{feature}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "proofprobe"}), timeout=20) as r:
            dd = json.load(r)
        return {"explanation": "; ".join(e.get("description", "") for e in dd.get("explanations", [])) or None,
                "top_logits": dd.get("pos_str", [])[:8], "url": f"https://www.neuronpedia.org/llama3.1-8b/{L}-llamascope-res-32k/{feature}"}
    except Exception as e:  # noqa: BLE001
        return {"explanation": None, "error": str(e)[:100]}


def examples(feature):
    hits = []
    for i, a in enumerate(z["attempt_ids"]):
        if a not in rows:
            continue
        lo, hi = z["indptr"][i], z["indptr"][i + 1]
        j = np.searchsorted(z["feature"][lo:hi], feature)
        if j < hi - lo and z["feature"][lo + j] == feature:
            hits.append((float(z["max"][lo + j]), a, int(z["argmax"][lo + j])))
    hits.sort(reverse=True)
    out, seen = [], set()
    for val, a, pos in hits:
        if rows[a]["problem_id"] in seen:  # one example per problem, for variety
            continue
        seen.add(rows[a]["problem_id"])
        t = tokens[a]
        out.append({"attempt_id": a, "status": rows[a]["status"], "reasons": rows[a].get("reasons", []), "max": round(val, 2),
                    "left": detokenize(t[max(0, pos - WIN):pos]), "mid": detokenize(t[pos:pos + 1]),
                    "right": detokenize(t[pos + 1:pos + 1 + WIN // 2])})
        if len(out) == K:
            break
    n_fail = sum(rows[a]["status"] == "failed" for _, a, _ in hits)
    return out, len(hits), n_fail


res = []
for group, r in picks:
    ex, n_active, n_fail = examples(r["feature"])
    res.append({"group": group, **r, "neuronpedia": neuronpedia(r["feature"]), "n_active": n_active,
                "share_failing_when_active": round(n_fail / max(1, n_active), 2), "examples": ex})
    print(f"{group:40} #{r['feature']:5} {r['verdict']:26} NP: {res[-1]['neuronpedia'].get('explanation')}")
(d / f"{model}_feature_examples_L{L}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

e = html.escape
cards = []
for i, r in enumerate(res):
    np_ = r["neuronpedia"]
    exs = "".join(
        f"<div class='ex'><div class='meta'>{e(x['attempt_id'])} · <b class='{x['status']}'>{x['status']}</b>"
        f"{(' · ' + e(', '.join(x['reasons']))) if x['reasons'] else ''} · act {x['max']}</div>"
        f"<pre>{e(x['left'])}<mark>{e(x['mid'])}</mark>{e(x['right'])}</pre></div>" for x in r["examples"])
    cards.append(f"""<section data-f="{r['feature']}"><h2>#{r['feature']} <span class='grp'>{e(r['group'])}</span></h2>
<p class='stats'>q = {r['q']:.0e} · active in {r['n_active']} attempts ({r['share_failing_when_active']:.0%} failing) ·
syntax check: <b>{e(r['verdict'])}</b>, peaks on <code>{e(r['top_token'])}</code> in {r['top_token_share']:.0%} of attempts</p>
<p class='np'>Neuronpedia (web text): {e(np_.get('explanation') or 'no label')}
{f"· <a href='{np_['url']}' target='_blank'>page</a>" if np_.get('url') else ''}</p>
{exs}
<label>What does it seem to track in Dafny? <textarea data-k="desc"></textarea></label>
<label>Does the Neuronpedia label fit? <select data-k="np_fit"><option></option><option>yes</option><option>partly</option><option>no</option></select></label>
<label>Interpretable? <select data-k="interp"><option></option><option>clear</option><option>vague</option><option>no idea</option></select></label>
</section>""")

page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Feature Examples L{L}</title><style>
:root{{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--mark:#ffe08a;--card:#fff}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--ink:#f0efec;--ink2:#a8a7a2;--line:#33322f;--mark:#7a5c00;--card:#1d1d1b}}}}
body{{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:0 auto;padding:16px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:16px 0}}
h2{{font-size:17px;margin:0 0 4px}} .grp{{font-weight:400;color:var(--ink2);font-size:14px}}
.stats,.np,.meta{{color:var(--ink2);font-size:13px;margin:4px 0}} .np{{font-style:italic}}
pre{{white-space:pre-wrap;font-size:12.5px;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:8px;margin:4px 0 10px;overflow-x:auto}}
mark{{background:var(--mark);color:inherit;border-radius:3px;padding:0 2px;font-weight:700}}
.failed{{color:#c4501f}} .verified{{color:#1b8a60}}
label{{display:block;margin:6px 0;font-size:13px}} textarea{{width:100%;min-height:44px;font:inherit}}
button{{font:inherit;padding:6px 12px;margin-top:8px}}
</style></head><body>
<h1>Llama Scope layer {L}: top features, Dafny examples</h1>
<p class='stats'>For each feature: the attempts where it fires most (one per problem), with the peak token highlighted.
Neuronpedia labels come from ordinary web text. Notes save in this browser; use Export when done.</p>
{''.join(cards)}
<button id="exp">Export notes (JSON)</button>
<script>
const KEY="feature_examples_L{L}";let s={{}};try{{s=JSON.parse(localStorage.getItem(KEY)||"{{}}")}}catch(e){{}}
document.querySelectorAll("section").forEach(sec=>{{const f=sec.dataset.f;sec.querySelectorAll("[data-k]").forEach(el=>{{
 const k=el.dataset.k;if(s[f]&&s[f][k])el.value=s[f][k];
 el.addEventListener("input",()=>{{s[f]=s[f]||{{}};s[f][k]=el.value;try{{localStorage.setItem(KEY,JSON.stringify(s))}}catch(e){{}}}})}})}});
document.getElementById("exp").onclick=()=>{{const a=document.createElement("a");
 a.href=URL.createObjectURL(new Blob([JSON.stringify(s,null,1)],{{type:"application/json"}}));a.download=KEY+"_notes.json";a.click()}};
</script></body></html>"""
outp = d / "label_sheets" / f"feature_examples_L{L}.html"
outp.parent.mkdir(exist_ok=True)
outp.write_text(page)
print(f"wrote {outp}")
