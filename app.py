#!/usr/bin/env python3
"""
Local web UI for the detector.

    python app.py            # then open http://127.0.0.1:5055

Upload a screenshot, optionally the URL it was served from and the page HTML, and
the full pipeline runs: Stage 1 normalisation, Stage 2 components, Branches A/B/C,
Stage 4 fusion, Stage 5 decision, Stage 6 heatmap.

Everything stays on this machine. Nothing is uploaded anywhere.

Requires artifacts/model.pkl — build it once with:
    python scripts/build_model.py --brands 24 --ref 16
"""

import base64
import io
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from flask import Flask, render_template_string, request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from visionphish.branches import (GlobalEncoder, branch_a_distance,   # noqa: E402
                                  build_tree, css_units_from_html, phash64)
from visionphish.decide import (FEATURE_NAMES, deception_heatmap,     # noqa: E402
                                domain_consistent, overlay_heatmap)
from visionphish.pipeline import score_pair                           # noqa: E402
from visionphish.stages import heuristic_detector, stage1, stage2     # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 24 * 1024 * 1024

MODEL = None
ENCODER = None


def boot():
    """Load the bundle and the encoder once; ResNet-50 is slow to construct."""
    global MODEL, ENCODER
    if MODEL is None:
        mp = ROOT / "artifacts" / "model.pkl"
        if not mp.is_file():
            raise FileNotFoundError(
                "artifacts/model.pkl missing — run scripts/build_model.py first")
        with open(mp, "rb") as fh:
            MODEL = pickle.load(fh)
        ENCODER = GlobalEncoder()
    return MODEL, ENCODER


class _Blank:
    """User input has no sidecar annotation files, so Stage 2 falls back to pixels."""
    has_css = has_html = False

    def read_logo_boxes(self):
        return []

    def read_element_boxes(self):
        return []


def to_data_uri(rgb, max_w=900):
    h, w = rgb.shape[:2]
    if w > max_w:
        rgb = cv2.resize(rgb, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        return ""
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def analyse(image_bytes, url, html):
    B, enc = boot()
    brands = B["brands"]
    t0 = time.perf_counter()

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return {"error": "That file could not be decoded as an image."}

    tmp = Path("/tmp/_vp_upload.png")
    cv2.imwrite(str(tmp), bgr)
    norm = stage1(tmp)
    if norm is None:
        return {"error": "That file could not be decoded as an image."}

    comps = stage2(_Blank(), norm, detector=heuristic_detector)
    logos = [c for c in comps if c.ctype == "logo"]

    q = {
        "signature": norm.signature,
        "comp_recs": [{"ctype": c.ctype, "hash": phash64(c.patch), "key": c.key()}
                      for c in comps[:48]],
        "tree": build_tree(comps, max_nodes=48),
        "css_units": css_units_from_html(html) if html else Counter(),
        "logo_embs": [],
    }
    if logos:
        patches = []
        for c in logos:
            lp = c.patch
            if lp is not None and lp.size > 64:
                patches.append(cv2.resize(lp, (224, 224), interpolation=cv2.INTER_AREA))
        if patches:
            q["logo_embs"] = list(enc.embed(patches))

    X = np.full((len(brands), len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    by_brand = {}
    for p in B["ref_profiles"]:
        by_brand.setdefault(p["brand"], []).append(p)
    for bi, b in enumerate(brands):
        if by_brand.get(b):
            X[bi] = score_pair(q, by_brand[b])
    X[:, 0] = branch_a_distance(enc.embed([norm.cnn]), B["ref_emb"],
                                B["ref_brands"], brands)[0]

    scores = B["fusion"].score(X)
    T = B["thresholds"]
    order = np.argsort(-scores)
    top = int(order[0])
    brand = brands[top]

    host = (urlparse(url).hostname or "") if url else ""
    runner = float(scores[int(order[1])]) if len(order) > 1 else 0.0
    margin = float(scores[top] - runner)
    open_threshold = float(B.get("open_set_threshold", -np.inf))
    open_margin = float(B.get("open_set_margin", 0.0))
    known = bool(scores[top] >= open_threshold and margin >= open_margin)
    flagged = bool(known and scores[top] - T[top] >= 0)
    consistent = domain_consistent(host, brand, B["brand_domains"]) if host else None

    if not host:
        verdict, vclass = "Brand identified — verdict needs a URL", "unknown"
        detail = ("Phishing here means the brand on screen disagrees with the domain "
                  "serving the page. That cannot be judged from pixels alone, so add "
                  "the URL to get a verdict.")
    elif not known:
        verdict, vclass = "Unknown / outside reference set", "unknown"
        detail = ("The page does not separate strongly enough from the reference "
                  "brands to identify a reliable known target. It is not forced into "
                  "one of the 24 brands.")
    elif consistent is None:
        verdict, vclass = "Cannot verify this brand", "unknown"
        detail = (f"The page best matches {brand}, but no authoritative domain is on "
                  f"record for it, so the consistency check cannot run. No conclusion "
                  f"either way.")
    elif not flagged:
        verdict, vclass = "No brand matched", "unknown"
        detail = ("No reference brand scored above its threshold. That means either "
                  "the page imitates no brand in the 24-brand list, or the detector "
                  "failed to find the logo. It is not evidence the page is safe.")
    elif consistent is False:
        verdict, vclass = "Likely phishing", "bad"
        detail = (f"The page presents as {brand}, but it is served from {host}, "
                  f"which is not a domain belonging to that brand. If {brand} is not "
                  f"actually the brand shown, this is a false alarm — the list covers "
                  f"only 24 brands and anything outside it is forced onto the nearest "
                  f"one.")
    else:
        verdict, vclass = "Consistent — looks legitimate", "good"
        detail = (f"The page presents as {brand} and is served from {host}, "
                  f"which belongs to that brand.")

    heat = deception_heatmap(comps, {c.key(): c.prominence for c in comps},
                             (norm.height, norm.width))
    overlay = overlay_heatmap(norm.rgb, heat)

    # The raw score is a per-brand logistic probability from a task with one
    # positive against 23 negatives, so its base rate is 1/24 = 0.042 and a CORRECT
    # match typically lands at 0.07-0.25. Shown unmodified it reads as "6.8% likely",
    # which is not what it means. What carries the signal is the ranking and the gap
    # to the runner-up, so display a normalised share plus that margin.
    total = float(scores.sum()) or 1.0
    runner = float(scores[int(order[1])]) if len(order) > 1 else 0.0
    margin = float(scores[top]) - runner
    rel_top = float(scores[top]) / total

    if margin >= 0.15 and rel_top >= 0.35:
        strength, sclass = "Clear separation from the runner-up", "good"
    elif margin >= 0.05:
        strength, sclass = "Modest separation — treat as a lead, not a finding", "unknown"
    else:
        strength, sclass = ("Inconclusive — the top candidates are nearly tied",
                            "weak")

    ranked = [{"brand": brands[int(i)], "score": float(scores[int(i)]),
               "share": float(scores[int(i)]) / total,
               "thresh": float(T[int(i)]),
               "over": bool(scores[int(i)] - T[int(i)] >= 0)}
              for i in order[:6]]

    feats = [{"name": n,
              "value": None if np.isnan(X[top, i]) else float(X[top, i]),
              "branch": ("A" if i == 0 else "B" if i <= 4 else "C")}
             for i, n in enumerate(FEATURE_NAMES)]

    return {
        "verdict": verdict, "vclass": vclass, "detail": detail,
        "strength": strength, "sclass": sclass,
        "margin": margin, "rel_top": rel_top,
        "brand": brand, "score": float(scores[top]), "thresh": float(T[top]),
        "host": host, "url": url,
        "ranked": ranked, "feats": feats,
        "n_comps": len(comps), "n_logos": len(logos),
        "elapsed": time.perf_counter() - t0,
        "shot": to_data_uri(norm.rgb),
        "heat": to_data_uri(overlay),
        "size": f"{norm.width}x{norm.height}",
        "has_html": bool(html),
    }


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phish Check</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wght@500;600;700&family=Source+Sans+3:wght@400;600&family=JetBrains+Mono:wght@400;500&display=swap">
<style>
:root{color-scheme:light;--ground:#F3F5F4;--surface:#fff;--sunken:#EAEEEC;--ink:#14191A;
--ink2:#4C5756;--ink3:#7B8684;--rule:#D5DBD9;--rule2:#E5EAE8;--accent:#1F6A5E;
--blue:#2a78d6;--good:#0F7B52;--bad:#A33C1C;--warn:#8A6514;
--fd:"Archivo",Helvetica,Arial,sans-serif;--fb:"Source Sans 3",Helvetica,Arial,sans-serif;
--fm:"JetBrains Mono",ui-monospace,Menlo,monospace}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]){color-scheme:dark;
--ground:#0E1212;--surface:#161A1B;--sunken:#121616;--ink:#E8EDEB;--ink2:#A2AEAC;
--ink3:#707D7B;--rule:#252C2D;--rule2:#1C2223;--accent:#5FBFAD;--blue:#3987e5;
--good:#4BBE8C;--bad:#E08A62;--warn:#D4A843}}
*{box-sizing:border-box}
body{margin:0;background:var(--ground);color:var(--ink);font-family:var(--fb);
font-size:16px;line-height:1.6;-webkit-font-smoothing:antialiased}
.wrap{max-width:60rem;margin:0 auto;padding:clamp(1.5rem,4vw,3rem) clamp(1rem,4vw,2rem) 4rem}
.kicker{font-family:var(--fm);font-size:.66rem;letter-spacing:.15em;text-transform:uppercase;
color:var(--ink3);margin:0 0 .8rem}
h1{font-family:var(--fd);font-weight:700;font-size:clamp(1.9rem,5vw,2.8rem);line-height:1.05;
letter-spacing:-.025em;margin:0 0 .7rem}
.lede{color:var(--ink2);max-width:40rem;margin:0 0 2rem}
form{background:var(--surface);border:1px solid var(--rule);border-radius:4px;
padding:1.4rem clamp(1rem,3vw,1.6rem);display:flex;flex-direction:column;gap:1.1rem}
label{display:flex;flex-direction:column;gap:.4rem}
label .l{font-family:var(--fm);font-size:.66rem;letter-spacing:.1em;text-transform:uppercase;color:var(--ink3)}
label .h{font-size:.84rem;color:var(--ink3);font-weight:400}
input[type=text],input[type=file],textarea{font-family:var(--fb);font-size:.93rem;
padding:.6rem .7rem;border:1px solid var(--rule);border-radius:3px;background:var(--ground);
color:var(--ink);width:100%}
textarea{font-family:var(--fm);font-size:.78rem;min-height:5rem;resize:vertical}
input:focus-visible,textarea:focus-visible,button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
button{font-family:var(--fd);font-size:.97rem;font-weight:600;padding:.7rem 1.4rem;
border:0;border-radius:3px;background:var(--blue);color:#fff;cursor:pointer;align-self:flex-start}
button:hover{opacity:.9}
.verdict{border:1px solid var(--rule);border-left:5px solid var(--ink3);border-radius:4px;
background:var(--surface);padding:1.3rem 1.5rem;margin:2rem 0 1.4rem}
.verdict.bad{border-left-color:var(--bad)}.verdict.good{border-left-color:var(--good)}
.verdict.unknown{border-left-color:var(--warn)}
.verdict h2{font-family:var(--fd);font-size:1.35rem;margin:0 0 .4rem;letter-spacing:-.01em}
.verdict.bad h2{color:var(--bad)}.verdict.good h2{color:var(--good)}.verdict.unknown h2{color:var(--warn)}
.verdict p{margin:0;color:var(--ink2);font-size:.95rem;max-width:44rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(15rem,1fr));gap:1.1rem;margin-bottom:1.4rem}
.card{background:var(--surface);border:1px solid var(--rule);border-radius:4px;padding:1.1rem 1.2rem}
.card h3{font-family:var(--fm);font-size:.64rem;letter-spacing:.11em;text-transform:uppercase;
color:var(--ink3);margin:0 0 .8rem}
.bar{display:grid;grid-template-columns:1fr auto;gap:.3rem .7rem;align-items:center;margin-bottom:.55rem}
.bar .n{font-size:.87rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.bar .v{font-family:var(--fm);font-size:.78rem;color:var(--ink2);font-variant-numeric:tabular-nums}
.bar .t{grid-column:1/-1;height:6px;background:var(--sunken);border-radius:3px;overflow:hidden}
.bar .t i{display:block;height:100%;background:var(--blue);border-radius:3px}
.bar.top .t i{background:var(--accent)}
table{width:100%;border-collapse:collapse;font-size:.84rem}
td{padding:.33rem 0;border-bottom:1px solid var(--rule2);font-family:var(--fm);
font-variant-numeric:tabular-nums}
td:first-child{color:var(--ink2)}td:last-child{text-align:right}
tr:last-child td{border-bottom:0}
.masked{color:var(--ink3);font-style:italic}
.note{font-size:.78rem;color:var(--ink3);margin:.9rem 0 0;line-height:1.45}
.note b{font-family:var(--fm);color:var(--ink2)}
.strength{font-size:.82rem;font-weight:600;margin:.6rem 0 0}
.strength.good{color:var(--good)}.strength.unknown{color:var(--warn)}
.strength.weak{color:var(--bad)}
.tag{font-family:var(--fm);font-size:.6rem;padding:.08em .35em;border-radius:2px;
background:var(--sunken);color:var(--ink3);margin-left:.4rem}
figure{margin:0}figure img{width:100%;border:1px solid var(--rule);border-radius:3px;display:block}
figcaption{font-size:.82rem;color:var(--ink2);margin-top:.5rem}
.shots{display:grid;grid-template-columns:repeat(auto-fit,minmax(17rem,1fr));gap:1.1rem;margin-bottom:1.4rem}
.caveat{background:var(--sunken);border:1px solid var(--rule);border-left:3px solid var(--warn);
border-radius:4px;padding:1.1rem 1.3rem;font-size:.89rem;color:var(--ink2)}
.caveat b{color:var(--ink)}
.caveat ul{margin:.5rem 0 0;padding-left:1.1rem}.caveat li{margin-bottom:.3rem}
.err{background:var(--surface);border:1px solid var(--bad);border-radius:4px;
padding:1rem 1.2rem;color:var(--bad);margin:1.5rem 0}
.meta{font-family:var(--fm);font-size:.72rem;color:var(--ink3);margin:1.5rem 0 0;
display:flex;flex-wrap:wrap;gap:.3rem 1.3rem}
</style></head><body><div class="wrap">

<p class="kicker">Vision-Based Detection of Phishing Websites</p>
<h1>Phish Check</h1>
<p class="lede">Upload a screenshot. The pipeline identifies which brand the page
presents as, then checks that against the domain serving it. Runs entirely on this
machine.</p>

<form method="post" enctype="multipart/form-data">
  <label><span class="l">Screenshot <span class="h">· required</span></span>
    <input type="file" name="image" accept="image/*" required></label>
  <label><span class="l">URL <span class="h">· needed for a phishing verdict</span></span>
    <input type="text" name="url" placeholder="https://example.com/login"
           value="{{ req_url or '' }}"></label>
  <label><span class="l">Page HTML <span class="h">· optional, enables the CSS channel</span></span>
    <textarea name="html" placeholder="Paste the page source (optional)">{{ req_html or '' }}</textarea></label>
  <button type="submit">Analyse</button>
</form>

{% if error %}<div class="err">{{ error }}</div>{% endif %}

{% if r %}
<div class="verdict {{ r.vclass }}">
  <h2>{{ r.verdict }}</h2>
  <p>{{ r.detail }}</p>
</div>

<div class="grid">
  <div class="card">
    <h3>Brand candidates · share of evidence</h3>
    {% for b in r.ranked %}
    <div class="bar {% if loop.first %}top{% endif %}">
      <span class="n">{{ loop.index }}. {{ b.brand }}</span>
      <span class="v">{{ (b.share*100)|round(1) }}%</span>
      <span class="t"><i style="width: {{ (b.share*100)|round(1) }}%"></i></span>
    </div>
    {% endfor %}
    <p class="note">Share of the total score across all 24 brands, which is what the
      ranking rests on. The raw per-brand score for the top match is
      <b>{{ '%.3f'|format(r.score) }}</b> — that is a one-against-23 probability with
      a 0.042 base rate, so a <i>correct</i> match normally sits between 0.07 and
      0.25. A low raw score is not by itself a failure; a small gap to the runner-up
      is.</p>
    <p class="strength {{ r.sclass }}">{{ r.strength }} · gap to #2 is
      {{ '%.3f'|format(r.margin) }}</p>
  </div>

  <div class="card">
    <h3>Branch features · best match</h3>
    <table>
      {% for f in r.feats %}
      <tr><td>{{ f.name }}<span class="tag">{{ f.branch }}</span></td>
        <td>{% if f.value is none %}<span class="masked">masked</span>
            {% else %}{{ '%.3f'|format(f.value) }}{% endif %}</td></tr>
      {% endfor %}
    </table>
  </div>
</div>

<div class="shots">
  <figure><img src="{{ r.shot }}" alt="The screenshot you uploaded">
    <figcaption>Input · {{ r.size }}</figcaption></figure>
  <figure><img src="{{ r.heat }}" alt="Deception heatmap overlay highlighting the regions that drove the decision">
    <figcaption>Stage 6 deception heatmap — warm regions carry the evidence</figcaption></figure>
</div>

<p class="meta">
  <span>{{ r.n_comps }} components, {{ r.n_logos }} logo candidates</span>
  <span>{{ '%.1f'|format(r.elapsed) }}s</span>
  <span>{% if r.has_html %}HTML supplied{% else %}no HTML — CSS channel masked{% endif %}</span>
  {% if r.host %}<span>{{ r.host }}</span>{% endif %}
</p>
{% endif %}

<div class="caveat" style="margin-top:2rem">
  <b>How far to trust this</b>
  <ul>
    <li>Measured <b>58% top-1</b> (79% top-3) on 24 genuinely-novel pages, against
      4.2% chance. Useful, not authoritative.</li>
    <li>Components come from a heuristic detector, not a trained one — it finds the
      logo well on roughly 12% of pages and misses entirely on 41%.</li>
    <li><b>Reference profiles are phishing pages, not legitimate brand pages.</b>
      Uploading a screenshot of a real brand's own site is out-of-distribution — the
      references are mostly credential-harvest forms, so a genuine homepage may match
      none of them. The tool is built to recognise imitations, not to confirm that a
      real site is real.</li>
    <li>Thresholds are not calibrated against benign traffic, so <b>"no brand matched"
      is not evidence a page is safe</b>.</li>
    <li>Closed set of 24 brands. An unlisted brand is still mapped to the nearest
      listed one.</li>
  </ul>
</div>

</div></body></html>"""


def print_report(r, filename):
    """Echo the verdict shown in the browser to the terminal running the server."""
    print(f"\n{'=' * 64}", flush=True)
    print(f"{filename}  ({r['size']}, {r['elapsed']:.1f}s)")
    print(f"URL      : {r['url'] or '(none)'}")
    print(f"VERDICT  : {r['verdict']}")
    print(f"           {r['detail']}")
    print(f"STRENGTH : {r['strength']}  "
          f"(margin {r['margin']:.3f}, share {r['rel_top']:.1%})")
    print("Brand candidates:")
    for i, c in enumerate(r["ranked"], 1):
        mark = "  over threshold" if c["over"] else ""
        print(f"  {i}. {c['brand']:<28} share {c['share']:6.1%}  "
              f"score {c['score']:.3f}  thresh {c['thresh']:.3f}{mark}")
    print(f"Features for {r['brand']}:")
    for f in r["feats"]:
        v = "n/a" if f["value"] is None else f"{f['value']:.4f}"
        print(f"  [{f['branch']}] {f['name']:<24} {v}")
    print(f"Components: {r['n_comps']} ({r['n_logos']} logo)  "
          f"HTML: {'yes' if r['has_html'] else 'no'}")
    print("=" * 64, flush=True)


@app.route("/", methods=["GET", "POST"])
def index():
    r = error = None
    req_url = req_html = ""
    if request.method == "POST":
        req_url = (request.form.get("url") or "").strip()
        req_html = (request.form.get("html") or "").strip()
        f = request.files.get("image")
        if not f or not f.filename:
            error = "Choose a screenshot first."
        else:
            try:
                out = analyse(f.read(), req_url, req_html)
                if "error" in out:
                    error = out["error"]
                else:
                    r = out
                    print_report(r, f.filename)
            except FileNotFoundError as exc:
                error = str(exc)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        if error:
            print(f"\nERROR: {error}", flush=True)
    return render_template_string(PAGE, r=r, error=error,
                                  req_url=req_url, req_html=req_html[:4000])


if __name__ == "__main__":
    import os
    # 5000 is squatted by macOS Control Center (AirPlay Receiver), which answers on
    # the same port and shadows Flask for anything resolving via ::1.
    port = int(os.environ.get("PORT", "5055"))
    print("loading model ...", flush=True)
    boot()
    print(f"ready -> http://127.0.0.1:{port}", flush=True)
    app.run(host="127.0.0.1", port=port, debug=False)
