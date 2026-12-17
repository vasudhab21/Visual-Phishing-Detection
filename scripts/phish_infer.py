#!/usr/bin/env python3
"""
Score one page with the bundles written by phish_detect.py --save-model.

    python scripts/phish_infer.py shot.png [--url https://...] [--html page.html]

Three bundles, one per set of inputs, each evaluated on held-out pages under the same inputs:
    artifacts/detector/screenshot.pkl   screenshot only
    artifacts/detector/url.pkl          screenshot + the URL it was served from
    artifacts/detector/full.pkl         screenshot + URL + page HTML
The richest bundle the inputs allow is used.
"""

import argparse
import pickle
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from brand_id_bench import combine                                        # noqa: E402
from phish_detect import (apply_probe, emb_vec, featurize, html_feats,     # noqa: E402
                          ocr_brand_scores, on_domain, text_scores)
from phish_ocr import run_ocr                                              # noqa: E402
from rp_fast import Dino, crops_of, fuse                                   # noqa: E402

BUNDLE_DIR = ROOT / "artifacts" / "detector"

SIGNAL_TEXT = {
    "visual_phish_score": "Overall look resembles phishing kits rather than real websites",
    "text_phish_score": "Wording on the page resembles phishing pages",
    "text_pred": "The matched brand's name appears on the page",
    "ocr_login": "Sign-in / verify / password words on screen",
    "sim_fused": "How strongly the page matches a known brand",
    "margin": "How clearly one brand stands out from the rest",
    "logo_cos": "Logo similarity to the matched brand",
    "page_cos": "Whole-page similarity to the matched brand",
    "header_cos": "Header similarity to the matched brand",
    "dom_match": "Served from the matched brand's own domain",
    "dom_known": "Served from a known brand domain",
}


def crop_browser_bar(img):
    """Cut a browser toolbar off the top: the lowest full-width separator line in the top 22%
    below which the content starts. Returns the image unchanged when no clear bar is found."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.int16)
    h = g.shape[0]
    lim = int(0.22 * h)
    best = None
    for y in range(20, lim):
        row, nxt = g[y], g[y + 1]
        if row.std() < 4 and np.abs(row.mean() - nxt.mean()) > 6 and np.abs(row - nxt).mean() > 6:
            best = y + 1
    return img[best:] if best else img


class Detector:
    def __init__(self, bundle_dir=BUNDLE_DIR):
        self.b = {}
        for m in ("screenshot", "url", "full"):
            p = Path(bundle_dir) / f"{m}.pkl"
            if p.is_file():
                self.b[m] = pickle.loads(p.read_bytes())
        if not self.b:
            raise FileNotFoundError(f"no bundles in {bundle_dir}; run phish_detect.py --save-model")
        any_b = next(iter(self.b.values()))
        self.enc = Dino(any_b["arch"])
        self.k = any_b["logos"]

    def embed(self, path):
        c = crops_of(str(path), "upload", self.k)
        if c is None:
            return None, None
        Ep, Eh = self.enc([c["page"]]), self.enc([c["header"]])
        El = self.enc(c["logos"]) if c["logos"] else np.zeros((0, Ep.shape[1]), np.float32)
        e = {"page": Ep[0], "header": Eh[0], "hvalid": c["hvalid"], "logos": El,
             "valid": np.array(c["valid"], bool), "boxes": c["boxes"], "src": c["src"]}
        return e, c

    def predict(self, image_rgb, url="", html="", crop_bar=False, budget=0.02):
        host = (urlparse(url if "://" in url else "http://" + url).hostname or "") if url else ""
        mode = "full" if (host and html and "full" in self.b) else "url" if (host and "url" in self.b) else "screenshot"
        if mode not in self.b:
            mode = next(iter(self.b))
        B = self.b[mode]
        if crop_bar:
            image_rgb = crop_browser_bar(image_rgb)
        tmp = Path(tempfile.mkdtemp(prefix="phish_"))
        try:
            shot = tmp / "shot.png"
            cv2.imwrite(str(shot), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
            (tmp / "html.txt").write_text(html or "", encoding="utf-8")
            e, crops = self.embed(shot)
            if e is None:
                return {"error": "could not read the image"}
            from regionphish.regions import read_page
            disp, _ = read_page(str(shot))          # the exact view the model scored (boxes live here)
            known, dom = B["known"], B["domains_of"]
            ch = B["bank"].score([e])
            otx = run_ocr([str(shot)]).get(str(shot), "") if B.get("ocr", False) else ""
            T = ocr_brand_scores([otx], known)
            if mode == "full":
                T = T + text_scores([{"path": str(shot)}], known, dom)
            parts = {"knn": fuse(ch, B["w_knn"]), "probe": apply_probe(B["probe"], [e], len(known)), "text": T}
            S = combine(parts, B["w_mix"])
            X, pred = featurize([{"path": str(shot), "host": host}], ch, S, known, dom, T, [otx])
            vis = float(B["vis_lr"].predict_proba(emb_vec(e)[None])[0, 1])
            doc = otx + (" " + html_feats(tmp)[0][:20000] if mode == "full" else "")
            tvis = float(B["txt_lr"].predict_proba([doc])[0, 1]) if "txt_lr" in B else 0.0
            X = np.column_stack([X, [vis], [tvis]])
            full_names = B["feats_all"]
            allow = mode != "screenshot" and X[0, full_names.index("dom_known")] == 1
            Xs = X[:, [full_names.index(f) for f in B["fnames"]]]
            prob = 0.0 if allow else float(B["clf"].predict_proba(Xs)[0, 1])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        thr = B["thresholds"]
        hi = B.get("thr_acc", thr[min(thr, key=lambda t: abs(t - budget))])   # best-accuracy point
        lo = min(thr[0.10], 0.6 * hi)                                         # "suspicious" band below it
        verdict = "phishing" if prob > hi else "suspicious" if prob > lo else "legitimate"

        s = np.nan_to_num(S[0], nan=-9.0)
        p = np.exp((s - s.max()) * 2.0); p /= p.sum()
        top = np.argsort(-s)[:3]
        b0 = int(pred[0])
        brand = known[b0]
        on_brand_domain = bool(host) and on_domain(host, dom.get(brand, []))
        match = B["bank"].best_logo_match(e, b0)
        ref_logo = None
        if match:
            k, rpath, rbox, cos = match
            try:
                from regionphish.regions import read_page
                rimg, rboxes = read_page(rpath, boxes=True, max_logos=self.k)
                x1, y1, x2, y2 = rboxes[rbox]
                ref_logo = {"image": rimg[y1:y2, x1:x2], "cos": cos, "query_box": e["boxes"][k]}
            except Exception:
                ref_logo = None

        signals = []
        for name, val in zip(full_names, X[0]):
            if name in B["fnames"] and name in SIGNAL_TEXT:
                signals.append({"name": name, "text": SIGNAL_TEXT[name], "value": float(val)})

        return {
            "mode": mode, "verdict": verdict, "prob": prob, "thr_phish": float(hi), "thr_susp": float(lo),
            "allow_listed": bool(allow), "host": host,
            "brand": brand, "brand_conf": float(p[b0]),
            "top_brands": [(known[i], float(p[i])) for i in top],
            "on_brand_domain": on_brand_domain,
            "visual_phish": vis, "text_phish": tvis, "ocr_text": otx[:600], "signals": signals,
            "view": disp, "boxes": e["boxes"],
            "ref_logo": ref_logo, "logo_source": e["src"],
        }


UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0.0.0 Safari/537.36")


def render_url(url, timeout_ms=25000):
    """Open the URL in headless Chromium at the training viewport (1920x1080) and return
    (rgb screenshot, page HTML, final URL after redirects). Downloads are refused; nothing is
    typed or submitted on the page."""
    from playwright.sync_api import sync_playwright
    if "://" not in url:
        url = "http://" + url
    with sync_playwright() as pw:
        br = pw.chromium.launch(headless=True, args=["--disable-blink-features=AutomationControlled"])
        try:
            ctx = br.new_context(user_agent=UA, viewport={"width": 1920, "height": 1080}, locale="en-US",
                                 ignore_https_errors=True, accept_downloads=False)
            page = ctx.new_page()
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            try:
                page.wait_for_load_state("networkidle", timeout=6000)
            except Exception:
                pass
            page.wait_for_timeout(800)
            png = page.screenshot(full_page=False)
            html, final = page.content(), page.url
        finally:
            br.close()
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB), html, final


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--url", default="")
    ap.add_argument("--html", default="")
    ap.add_argument("--crop-bar", action="store_true")
    a = ap.parse_args()
    img = cv2.cvtColor(cv2.imread(a.image), cv2.COLOR_BGR2RGB)
    html = Path(a.html).read_text(errors="replace") if a.html else ""
    r = Detector().predict(img, a.url, html, a.crop_bar)
    print(f"{r['verdict'].upper()}  p(phish)={r['prob']:.3f}  inputs={r['mode']}")
    print("looks like:", ", ".join(f"{b} {c:.0%}" for b, c in r["top_brands"]))


if __name__ == "__main__":
    main()
