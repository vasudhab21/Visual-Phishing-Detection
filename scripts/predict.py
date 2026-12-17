#!/usr/bin/env python3
"""
Score a single page: which brand does it present as, and is that consistent with the
domain serving it?

    python scripts/predict.py --image shot.png --url https://suspicious.example/login

Inputs
  --image   required. A screenshot of the page.
  --url     optional. Enables the Stage 5 domain-consistency check; without it the
            tool reports the brand but cannot judge phishing, because "phishing"
            here means brand and domain disagree.
  --html    optional. Supplies the CSS channel (Eq. 10) from <style> blocks and
            inline attributes.

Read the verdict with these limits in mind
  * Components are proposed by `heuristic_detector`, not a trained detector.
    Measured against the corpus's own logo annotations it reaches IoU >= 0.5 on 12%
    of pages and misses entirely on 41%. Brand identification on arbitrary input is
    therefore materially worse than the benchmark figures.
  * The reference profiles are phishing pages from the corpus, not legitimate brand
    pages. The system matches "pages that imitate brand X", which is close to but not
    the same as "brand X's real identity".
  * Thresholds were calibrated against wrong-brand phishing rather than against
    legitimate pages, because the benign corpus is not installed. The phish/benign
    call is indicative; the brand ranking is the more meaningful output.
  * Only the brands in the bundle can be recognised. This is closed-set: an
    unlisted brand will still be mapped to the nearest listed one.
"""

import argparse
import pickle
import re
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visionphish.branches import (GlobalEncoder, branch_a_distance,   # noqa: E402
                                  build_tree, css_units_from_html, phash64)
from visionphish.decide import (FEATURE_NAMES, deception_heatmap,     # noqa: E402
                                domain_consistent, overlay_heatmap)
from visionphish.pipeline import score_pair                           # noqa: E402
from visionphish.stages import (heuristic_detector, resolve_detector,  # noqa: E402
                                stage1, stage2)


class _Blank:
    """Stands in for a corpus Sample: user input has no sidecar annotation files."""
    has_css = False
    has_html = False

    def read_logo_boxes(self):
        return []

    def read_element_boxes(self):
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--url", default="")
    ap.add_argument("--html", default="")
    ap.add_argument("--model", default="artifacts/model.pkl")
    ap.add_argument("--heatmap", default="", help="path to write the overlay PNG")
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    mp = Path(args.model)
    if not mp.is_file():
        sys.exit(f"error: {mp} not found. Run scripts/build_model.py first.")
    with open(mp, "rb") as fh:
        B = pickle.load(fh)
    brands = B["brands"]

    img = Path(args.image)
    if not img.is_file():
        sys.exit(f"error: image not found: {img}")

    norm = stage1(img)
    if norm is None:
        sys.exit(f"error: could not decode {img}")

    # Use whatever detector built the bundle's references. A screenshot has no
    # sidecar annotations, so a bundle built from corpus annotations cannot be
    # matched symmetrically here -- say so rather than quietly comparing a
    # ground-truth reference against a guessed query.
    bundle_src = B.get("component_source", "annotations")
    if bundle_src == "annotations":
        detector, query_src = heuristic_detector, "detector:heuristic"
        source_warning = (
            "references in this bundle were built from corpus ground-truth\n"
            "  annotations, but this screenshot has none, so its components come\n"
            "  from the pixel heuristic instead. The two sides are not in the same\n"
            "  feature space and the ranking below is unreliable. Rebuild with\n"
            "  `build_model.py --detector heuristic` for a symmetric bundle.")
    else:
        spec = B.get("meta", {}).get("detector", "heuristic")
        detector, query_src = resolve_detector(spec)
        source_warning = None

    comps = stage2(_Blank(), norm, detector=detector, source="detector")
    logos = [c for c in comps if c.ctype == "logo"]

    html = ""
    if args.html:
        hp = Path(args.html)
        if hp.is_file():
            html = hp.read_text(encoding="utf-8", errors="replace")

    enc = GlobalEncoder()
    q = {
        "signature": norm.signature,
        "comp_recs": [{"ctype": c.ctype, "hash": phash64(c.patch), "key": c.key()}
                      for c in comps[:48]],
        "tree": build_tree(comps, max_nodes=48),
        "css_units": css_units_from_html(html) if html else Counter(),
        "logo_embs": [],
    }
    if logos:
        import cv2
        patches = []
        for c in logos:
            lp = c.patch
            if lp is not None and lp.size and lp.shape[0] >= 4 and lp.shape[1] >= 4:
                patches.append(cv2.resize(lp, (224, 224), interpolation=cv2.INTER_AREA))
        if patches:
            q["logo_embs"] = list(enc.embed(patches))

    # Branch A against the stored reference embeddings.
    q_emb = enc.embed([norm.cnn])
    d_global = branch_a_distance(q_emb, B["ref_emb"], B["ref_brands"], brands)[0]

    by_brand = {}
    for p in B["ref_profiles"]:
        by_brand.setdefault(p["brand"], []).append(p)

    X = np.full((len(brands), len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    for bi, b in enumerate(brands):
        refs = by_brand.get(b, [])
        if refs:
            X[bi] = score_pair(q, refs)
    X[:, 0] = d_global

    scores = B["fusion"].score(X)
    T = B["thresholds"]
    order = np.argsort(-scores)

    host = urlparse(args.url).hostname or "" if args.url else ""
    top = int(order[0])
    brand = brands[top]
    runner = float(scores[int(order[1])]) if len(order) > 1 else 0.0
    margin = float(scores[top] - runner)
    open_threshold = float(B.get("open_set_threshold", -np.inf))
    open_margin = float(B.get("open_set_margin", 0.0))
    known = bool(scores[top] >= open_threshold and margin >= open_margin)
    consistent = domain_consistent(host, brand, B["brand_domains"]) if host else None
    flagged = bool(known and scores[top] - T[top] >= 0)

    # ---- report ----
    print("=" * 66)
    print(f"  {img.name}")
    if args.url:
        print(f"  {args.url[:60]}")
    print("=" * 66)

    print(f"\nStage 2 — components: {len(comps)}  (logo candidates: {len(logos)})")
    print(f"Channels available: " + ", ".join(
        n for i, n in enumerate(FEATURE_NAMES) if not np.isnan(X[top, i])))

    print(f"\nTop {args.topk} brand candidates")
    for r in order[:args.topk]:
        r = int(r)
        bar = "#" * int(round(scores[r] * 28))
        print(f"  {brands[r][:26]:<27}{scores[r]:.3f}  {bar}")

    print(f"\nBest match     {brand}")
    print(f"Score          {scores[top]:.3f}   (brand threshold {T[top]:.3f})")
    print(f"Above threshold{'':<1} {flagged}")

    print(f"Open-set match  {known}  (score {scores[top]:.3f}, margin {margin:.3f})")
    if host:
        print(f"Served from    {host}")
        print(f"Domain matches the brand: {consistent}")
        if not known:
            verdict = ("UNKNOWN / OUTSIDE REFERENCE SET — the page did not separate "
                       "strongly enough from the 24 reference brands.")
        elif consistent is None:
            verdict = ("CANNOT VERIFY — no authoritative domain on record for "
                       f"{brand}, so the consistency check cannot run")
        elif not flagged:
            verdict = ("NO BRAND MATCHED — below threshold. Not evidence the page "
                       "is safe.")
        elif consistent is False:
            verdict = ("PHISHING — brand shown does not match the serving domain")
        else:
            verdict = "LEGITIMATE — brand shown matches the serving domain"
        print(f"\nVERDICT: {verdict}")

    print("\nFeature values for the best match")
    for i, n in enumerate(FEATURE_NAMES):
        v = X[top, i]
        print(f"  {n:<10}" + ("masked (unavailable)" if np.isnan(v) else f"{v:.3f}"))

    if args.heatmap:
        import cv2
        heat = deception_heatmap(comps, {c.key(): c.prominence for c in comps},
                                 (norm.height, norm.width))
        cv2.imwrite(args.heatmap,
                    cv2.cvtColor(overlay_heatmap(norm.rgb, heat), cv2.COLOR_RGB2BGR))
        print(f"\nheatmap -> {args.heatmap}")

    print("\n" + "-" * 66)
    if source_warning:
        print(f"SOURCE MISMATCH: {source_warning}")
        print("-" * 66)
    print(f"Component source: query={query_src}, references={bundle_src}")

    caveats = []
    if query_src == "detector:heuristic":
        caveats.append("the pixel logo heuristic reaches IoU>=0.5 on 12% of "
                       "annotated pages and misses entirely on 41%")
    if B.get("meta", {}).get("reference_kind") != "legitimate":
        caveats.append("references are phishing pages rather than legitimate "
                       "brand pages, so this matches 'pages imitating X' "
                       "rather than X's own identity")
    if not B.get("meta", {}).get("benign_calibrated"):
        caveats.append("thresholds are not calibrated against benign traffic, "
                       "so the phish/benign call has no measured false-positive "
                       "rate behind it")
    if caveats:
        print("Reliability — " + "; ".join(caveats) + ".")
        print("Treat the brand ranking as the trustworthy output.")


if __name__ == "__main__":
    main()
