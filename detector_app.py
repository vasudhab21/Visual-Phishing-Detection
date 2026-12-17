#!/usr/bin/env python3
"""
Phishing screenshot checker - local web UI.

    .venv/bin/python detector_app.py          # then open http://127.0.0.1:5056

Drop a screenshot of a web page. Optionally add the URL it was on (much more reliable: a page that
looks like PayPal but is not on paypal.com is the textbook phishing case) and the page HTML.
Everything runs on this machine; nothing is uploaded anywhere.

Needs artifacts/detector/{screenshot,url,full}.pkl - build them with:
    python scripts/phish_detect.py --manifest data/phishpedia_clean/manifest_slim.csv \
        --mode screenshot --save-model artifacts/detector/screenshot.pkl --out artifacts/detect_screenshot
    (same with --mode url and --mode full)
"""

import base64
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from phish_infer import Detector, render_url  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024
DET = None


def det():
    global DET
    if DET is None:
        DET = Detector()
    return DET


def png64(rgb, max_w=900):
    if rgb is None or rgb.size == 0:
        return None
    h, w = rgb.shape[:2]
    if w > max_w:
        rgb = cv2.resize(rgb, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf).decode() if ok else None


def eval_summary():
    """held-out test metrics of each bundle, read from its evaluation report"""
    out = {}
    for m in ("screenshot", "url", "full"):
        p = ROOT / "artifacts" / f"detect_{m}" / "results.md"
        if m == "full" and not p.is_file():
            p = ROOT / "artifacts" / "detect_v3" / "results.md"
        if not p.is_file():
            continue
        t = p.read_text()
        row = re.search(r"\| Full model[^|]*\|(.*)", t)
        bid = re.search(r"Brand identification top-1[^:]*: ([\d.]+%)", t)
        ba = re.search(r"\| best-accuracy \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", t)
        if row:
            v = [c.strip().split(" ")[0] for c in row.group(1).split("|")]
            out[m] = {"accuracy": v[0], "precision": v[1], "recall": v[2], "f1": v[3], "fpr": v[4],
                      "auroc": v[5], "brand_top1": bid.group(1) if bid else "-",
                      "best": dict(zip(["accuracy", "precision", "recall", "f1", "fpr"], ba.groups()))
                      if ba else None}
    return out


@app.post("/api/analyze")
def analyze():
    f = request.files.get("image")
    url = request.form.get("url", "").strip()
    html = request.form.get("html", "")
    t0 = time.perf_counter()
    live, final = False, ""
    if f and f.filename:
        img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return jsonify(error="that file is not an image OpenCV can read (use PNG or JPG)"), 400
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif url:
        try:                                  # no screenshot: open the page live and capture it
            img, html, final = render_url(url)
            live = True
        except Exception as exc:
            return jsonify(error=f"could not open {url}: {str(exc).splitlines()[0][:160]}"), 400
    else:
        return jsonify(error="add a screenshot or a URL"), 400
    r = det().predict(img, final or url, html, crop_bar=request.form.get("crop_bar") == "1" and not live)
    if "error" in r:
        return jsonify(r), 400
    view = r["view"].copy()
    ql = r["ref_logo"]["query_box"] if r["ref_logo"] else None
    for b in r["boxes"]:
        col = (220, 38, 38) if b == ql else (37, 99, 235)
        cv2.rectangle(view, b[:2], b[2:], col, 3)
    logo_q = None
    if ql:
        x1, y1, x2, y2 = ql
        logo_q = png64(r["view"][y1:y2, x1:x2], 240)
    return jsonify(
        live=live, final_url=final, ocr_text=r.get("ocr_text", ""),
        mode=r["mode"], verdict=r["verdict"], prob=r["prob"], thr_phish=r["thr_phish"], thr_susp=r["thr_susp"],
        allow_listed=r["allow_listed"], host=r["host"], brand=r["brand"], brand_conf=r["brand_conf"],
        top_brands=r["top_brands"], on_brand_domain=r["on_brand_domain"], visual_phish=r["visual_phish"],
        signals=r["signals"], view=png64(view), logo_query=logo_q,
        logo_ref=png64(r["ref_logo"]["image"], 240) if r["ref_logo"] else None,
        logo_cos=r["ref_logo"]["cos"] if r["ref_logo"] else None, logo_source=r["logo_source"],
        seconds=round(time.perf_counter() - t0, 2))


@app.get("/api/info")
def info():
    d = det()
    m = next(iter(d.b.values()))
    return jsonify(modes=list(d.b), brands=m["known"], evals=eval_summary())


@app.get("/")
def index():
    return PAGE


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phish Lens</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#16181d;--ink2:#5b6270;--line:#e3e6eb;--acc:#2563eb;
--red:#dc2626;--red-bg:#fef2f2;--amb:#b45309;--amb-bg:#fffbeb;--grn:#15803d;--grn-bg:#f0fdf4;--track:#eef0f3}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#0f1115;--card:#171a20;--ink:#e8eaee;
--ink2:#9aa1ad;--line:#2a2f38;--acc:#60a5fa;--red:#f87171;--red-bg:#2a1416;--amb:#fbbf24;--amb-bg:#2a2210;
--grn:#4ade80;--grn-bg:#0f2416;--track:#232831}}
:root[data-theme="dark"]{--bg:#0f1115;--card:#171a20;--ink:#e8eaee;--ink2:#9aa1ad;--line:#2a2f38;--acc:#60a5fa;
--red:#f87171;--red-bg:#2a1416;--amb:#fbbf24;--amb-bg:#2a2210;--grn:#4ade80;--grn-bg:#0f2416;--track:#232831}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
header{padding:22px 24px 6px;max-width:1180px;margin:auto}h1{margin:0;font-size:22px;letter-spacing:-.01em}
header p{margin:4px 0 0;color:var(--ink2)}
main{max-width:1180px;margin:auto;padding:16px 24px 40px;display:grid;grid-template-columns:360px 1fr;gap:20px}
@media (max-width:900px){main{grid-template-columns:1fr;padding:12px 16px 32px}header{padding:18px 16px 4px}}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px}
.drop{border:2px dashed var(--line);border-radius:12px;padding:26px 14px;text-align:center;cursor:pointer;
transition:border-color .15s,background .15s}.drop.on{border-color:var(--acc);background:color-mix(in srgb,var(--acc) 7%,transparent)}
.drop img{max-width:100%;max-height:180px;border-radius:8px;display:block;margin:0 auto 8px}
.drop b{display:block}.drop small{color:var(--ink2)}
label{display:block;font-weight:600;font-size:13px;margin:14px 0 5px}
input[type=text],textarea{width:100%;border:1px solid var(--line);background:var(--bg);color:var(--ink);
border-radius:9px;padding:9px 11px;font:inherit}textarea{height:80px;font:12px ui-monospace,monospace}
.hint{color:var(--ink2);font-size:12.5px;margin-top:4px}.chk{display:flex;gap:8px;align-items:center;font-weight:500}
button{margin-top:16px;width:100%;border:0;border-radius:10px;padding:11px;background:var(--acc);color:#fff;
font:600 15px inherit;cursor:pointer}button:disabled{opacity:.5;cursor:default}
details{margin-top:6px}summary{cursor:pointer;color:var(--ink2);font-size:13px;margin-top:12px}
.empty{color:var(--ink2);text-align:center;padding:70px 20px}
.verdict{display:flex;gap:16px;align-items:center;border-radius:12px;padding:16px 18px}
.verdict .big{font-size:26px;font-weight:750;letter-spacing:-.01em}.verdict .sub{color:var(--ink2)}
.v-phishing{background:var(--red-bg);color:var(--red)}.v-suspicious{background:var(--amb-bg);color:var(--amb)}
.v-legitimate{background:var(--grn-bg);color:var(--grn)}.verdict .sub{color:inherit;opacity:.85}
.dot{width:44px;height:44px;border-radius:50%;display:grid;place-items:center;font-size:22px;flex:none;
background:currentColor}.dot span{color:var(--card)}
.meter{position:relative;height:10px;background:var(--track);border-radius:6px;margin:18px 0 4px}
.meter i{position:absolute;left:0;top:0;bottom:0;border-radius:6px}
.meter .tick{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--ink2)}
.scale{display:flex;justify-content:space-between;font-size:12px;color:var(--ink2)}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}
@media (max-width:600px){.grid2{grid-template-columns:1fr}}
h3{font-size:13px;text-transform:uppercase;letter-spacing:.05em;color:var(--ink2);margin:0 0 10px}
.brand{display:flex;justify-content:space-between;padding:6px 0;border-bottom:1px solid var(--line)}
.brand:last-child{border:0}.brand .bar{height:4px;background:var(--acc);border-radius:2px;margin-top:3px}
.logos{display:flex;gap:12px;align-items:center}.logos figure{margin:0;text-align:center;flex:1}
.logos img{max-width:100%;max-height:80px;background:#fff;border:1px solid var(--line);border-radius:8px;padding:4px}
.logos figcaption{font-size:12px;color:var(--ink2)}
.sig{display:grid;grid-template-columns:1fr 70px;gap:4px 10px;align-items:center;font-size:13.5px;padding:5px 0}
.sig .v{font-variant-numeric:tabular-nums;text-align:right;color:var(--ink2)}
.shot img{width:100%;border-radius:10px;border:1px solid var(--line)}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:10px}
.kpi{border:1px solid var(--line);border-radius:10px;padding:10px}.kpi b{display:block;font-size:13px}
.kpi span{font-size:12px;color:var(--ink2)}
.err{color:var(--red);margin-top:10px}.spin{display:inline-block;width:14px;height:14px;border:2px solid #fff;
border-right-color:transparent;border-radius:50%;animation:s .7s linear infinite;vertical-align:-2px;margin-right:6px}
@keyframes s{to{transform:rotate(360deg)}}
.mode{display:inline-block;font-size:12px;border:1px solid currentColor;border-radius:99px;padding:1px 8px;margin-left:6px}
</style></head><body>
<header><h1>Phish Lens</h1><p>Upload a screenshot of a web page, or paste a link to open it live. The model checks which brand the page imitates and whether it is a phishing page or the real site.</p></header>
<main>
<section class="card">
  <div id="drop" class="drop" tabindex="0"><div id="prev"></div><b>Drop a screenshot here</b><small>or click to choose · PNG or JPG · paste with ⌘V</small></div>
  <input id="file" type="file" accept="image/*" hidden>
  <label class="chk"><input id="crop" type="checkbox"> Screenshot includes the browser bar (crop it off)</label>
  <label for="url">Page URL <span style="font-weight:400;color:var(--ink2)">(paste a link alone to check it live)</span></label>
  <input id="url" type="text" placeholder="https://example.com/login" autocomplete="off">
  <div class="hint">URL only, no screenshot: the page is opened live in a sandboxed headless browser (nothing is typed or submitted) and judged on its screenshot, HTML and real domain - the most accurate mode. Screenshot + URL: the URL is used for the domain check.</div>
  <details><summary>Page HTML (optional)</summary>
    <textarea id="html" placeholder="View source → copy → paste here (needs the URL too)"></textarea></details>
  <button id="go" disabled>Check this page</button>
  <div id="err" class="err"></div>
  <div id="evals" style="margin-top:18px"></div>
</section>
<section id="out" class="card"><div class="empty">Your result will appear here.</div></section>
</main>
<script>
const $=s=>document.querySelector(s);let file=null,info=null;
fetch('/api/info').then(r=>r.json()).then(j=>{info=j;renderEvals()}).catch(()=>{});
function pct(x){return (x*100).toFixed(x<0.1?1:0)+'%'}
function esc(s){return String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]))}
function renderEvals(){if(!info||!info.evals)return;const n={screenshot:'Screenshot only',url:'+ URL',full:'+ URL + HTML'};
 let h='<h3>Measured on held-out pages</h3><div class="kpis">';
 for(const m of ['screenshot','url','full']){const e=info.evals[m];if(!e)continue;
  const x=e.best||e;h+=`<div class="kpi"><b>${n[m]}</b><span>accuracy ${x.accuracy}<br>precision ${x.precision}<br>recall ${x.recall}<br>false alarms ${(x.fpr*100).toFixed(1)}%<br>brand ID ${e.brand_top1}</span></div>`}
 $('#evals').innerHTML=h+'</div><div class="hint">'+info.brands.length+' brands known. Held-out test pages, at the operating point the app uses for "Phishing".</div>'}
function ready(){$('#go').disabled=!(file||$('#url').value.trim())}
$('#url').addEventListener('input',ready);
function setFile(f){if(!f||!f.type.startsWith('image/'))return;file=f;ready();
 const u=URL.createObjectURL(f);$('#prev').innerHTML=`<img src="${u}" alt="">`;}
$('#drop').onclick=()=>$('#file').click();$('#file').onchange=e=>setFile(e.target.files[0]);
['dragenter','dragover'].forEach(t=>$('#drop').addEventListener(t,e=>{e.preventDefault();$('#drop').classList.add('on')}));
['dragleave','drop'].forEach(t=>$('#drop').addEventListener(t,e=>{e.preventDefault();$('#drop').classList.remove('on')}));
$('#drop').addEventListener('drop',e=>setFile(e.dataTransfer.files[0]));
document.addEventListener('paste',e=>{for(const it of e.clipboardData.items){if(it.type.startsWith('image/')){setFile(it.getAsFile());break}}});
$('#go').onclick=async()=>{if(!file&&!$('#url').value.trim())return;$('#err').textContent='';$('#go').disabled=true;
 $('#go').innerHTML='<span class="spin"></span>'+(file?'Analysing…':'Opening the page…');
 const fd=new FormData();if(file)fd.append('image',file);fd.append('url',$('#url').value);fd.append('html',$('#html').value);
 fd.append('crop_bar',$('#crop').checked?'1':'0');
 try{const r=await fetch('/api/analyze',{method:'POST',body:fd});const j=await r.json();
  if(!r.ok)throw new Error(j.error||'failed');render(j)}catch(e){$('#err').textContent=e.message}
 $('#go').disabled=false;$('#go').textContent='Check this page'};
function render(j){
 const V={phishing:['Phishing','!','This page imitates a brand and looks like a phishing kit.'],
  suspicious:['Suspicious','?','Some phishing signals. Check the address bar before typing anything.'],
  legitimate:['Looks legitimate','✓','No strong phishing signals found.']}[j.verdict];
 const modeTxt=j.live?'live page':{screenshot:'screenshot only',url:'screenshot + URL',full:'screenshot + URL + HTML'}[j.mode];
 let why=V[2];
 if(j.allow_listed)why=`Served from ${esc(j.host)}, a known brand domain.`;
 else if(j.host&&j.verdict!=='legitimate'&&!j.on_brand_domain)why=`Looks like ${esc(j.brand)}, but ${esc(j.host)} is not one of its domains.`;
 const col=j.verdict==='phishing'?'var(--red)':j.verdict==='suspicious'?'var(--amb)':'var(--grn)';
 let h=`<div class="verdict v-${j.verdict}"><div class="dot"><span>${V[1]}</span></div><div>
  <div class="big">${V[0]}</div><div class="sub">${why}</div></div></div>
  <div class="meter"><i style="width:${Math.max(2,j.prob*100)}%;background:${col}"></i>
   <div class="tick" style="left:${j.thr_susp*100}%" title="suspicious threshold"></div>
   <div class="tick" style="left:${j.thr_phish*100}%" title="phishing threshold"></div></div>
  ${j.live?`<div class="hint" style="margin-top:10px">Opened live${j.final_url?': '+esc(j.final_url):''}</div>`:''}
  <div class="scale"><span>Phishing probability <b style="color:var(--ink)">${pct(j.prob)}</b></span>
   <span>judged on<span class="mode">${modeTxt}</span> · ${j.seconds}s</span></div>`;
 if(j.mode==='screenshot')h+=`<div class="hint" style="margin-top:8px">Tip: add the URL. Without it the model cannot tell a real ${esc(j.brand)} page from a perfect copy.</div>`;
 h+='<div class="grid2"><div><h3>Looks like</h3>';
 for(const [b,c] of j.top_brands)h+=`<div class="brand"><div style="flex:1">${esc(b)}<div class="bar" style="width:${Math.max(3,c*100)}%"></div></div><div style="color:var(--ink2);margin-left:10px">${pct(c)}</div></div>`;
 h+='</div><div><h3>Logo match</h3>';
 if(j.logo_query&&j.logo_ref)h+=`<div class="logos"><figure><img src="${j.logo_query}" alt="logo on this page"><figcaption>on this page</figcaption></figure>
   <figure><img src="${j.logo_ref}" alt="reference logo"><figcaption>${esc(j.brand)} reference · ${(j.logo_cos*100).toFixed(0)}% similar</figcaption></figure></div>`;
 else h+='<div class="hint">No logo-like region was found near the top of the page.</div>';
 h+='</div></div><div style="margin-top:18px"><h3>Signals</h3>';
 for(const s of j.signals){const v=s.name.startsWith('dom_')?(s.value?'yes':'no'):s.value.toFixed(2);
  h+=`<div class="sig"><div>${esc(s.text)}</div><div class="v">${v}</div></div>`}
 h+=`</div><div class="shot" style="margin-top:16px"><h3>What the model saw</h3><img src="${j.view}" alt="analysed view">
  <div class="hint">Boxes: logo candidates (red = the one matched).</div></div>
  ${j.ocr_text?`<details style="margin-top:12px"><summary>Text read from the screenshot</summary><div class="hint" style="white-space:pre-wrap">${esc(j.ocr_text)}</div></details>`:''}`;
 $('#out').innerHTML=h}
</script></body></html>"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5056))
    print(f"Phish Lens on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
