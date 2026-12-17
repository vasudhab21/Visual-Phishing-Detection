#!/usr/bin/env python3
"""
End-to-end run: Stages 1-6 plus the branch ablation.

  split      leakage-safe, over visual duplicate groups
  profile    Stage 1 + Stage 2 for reference and query sides
  features   Branches A, B, C -> (query, brand, 6) tensor
  fuse       Stage 4, g(.) trained on one half of the queries
  decide     Stage 5, per-brand thresholds + domain consistency
  explain    Stage 6, deception heatmap for a few examples
  ablate     M0 (A) / A+B / A+C / A+B+C under one protocol

Usage:
  python scripts/run_experiment.py --root /Users/harsh/Downloads/phishpedia \
      --brands 24 --ref 5 --query 8
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visionphish.branches import GlobalEncoder                      # noqa: E402
from visionphish.data import load_index                             # noqa: E402
from visionphish.dedup import group_duplicates, visual_split        # noqa: E402
from visionphish.decide import (Fusion, TreeFusion, calibrate_thresholds,  # noqa: E402
                                decide, deception_heatmap,
                                overlay_heatmap)
from visionphish.pipeline import (BrandReference, build_feature_tensor,  # noqa: E402
                                  embed_logos, flatten_for_fusion,
                                  mask_branches, profile_sample)

# Brand -> legitimate domain(s), for the Stage 5 consistency check.
BRAND_DOMAINS = {
    "Outlook": ["outlook.com", "live.com", "microsoft.com"],
    "PayPal Inc.": ["paypal.com"],
    "Office365": ["office.com", "office365.com", "microsoft.com"],
    "Chase Personal Banking": ["chase.com"],
    "Microsoft OneDrive": ["onedrive.com", "microsoft.com", "live.com"],
    "Facebook, Inc.": ["facebook.com", "fb.com"],
    "Amazon.com Inc.": ["amazon.com"],
    "Netflix Inc.": ["netflix.com"],
    "DHL Airways, Inc.": ["dhl.com", "dhl.de"],
    "Bank of America": ["bankofamerica.com"],
    "Apple Inc.": ["apple.com", "icloud.com"],
    "LinkedIn Corporation": ["linkedin.com"],
    "Adobe Inc.": ["adobe.com"],
    "DGI (French Tax Authority)": ["impots.gouv.fr"],
    "Yahoo! Inc": ["yahoo.com"],
    "Dropbox, Inc.": ["dropbox.com"],
    "Wells Fargo & Company": ["wellsfargo.com"],
    "Itau Unibanco S.A": ["itau.com.br"],
    "IRS": ["irs.gov"],
    "WeTransfer": ["wetransfer.com"],
    "Orange": ["orange.fr", "orange.com"],
    "Instagram": ["instagram.com"],
    "AT&T Inc.": ["att.com"],
    "eBay Inc.": ["ebay.com"],
    "Google Inc.": ["google.com", "gmail.com"],
    "Alibaba": ["alibaba.com", "aliexpress.com"],
    "Steam": ["steampowered.com", "steamcommunity.com"],
    "RuneScape": ["runescape.com"],
    "Rakuten": ["rakuten.com", "rakuten.co.jp"],
    "Webmail Providers": [],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/Users/harsh/Downloads/phishpedia")
    ap.add_argument("--index", default="artifacts/index.json")
    ap.add_argument("--out", default="artifacts/run")
    ap.add_argument("--brands", type=int, default=24)
    ap.add_argument("--ref", type=int, default=5)
    ap.add_argument("--query", type=int, default=8)
    ap.add_argument("--cap", type=int, default=220, help="samples hashed per brand")
    ap.add_argument("--seed", type=int, default=0, help="split seed")
    ap.add_argument("--fusion", default="both", choices=["linear", "tree", "both"],
                    help="linear keeps branch attribution interpretable; tree shows "
                         "what the extra capacity recovers")
    ap.add_argument("--pool-seed", type=int, default=0,
                    help="seed for pool selection; held fixed across split seeds so "
                         "the expensive dedup is computed once and reused")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(m=""):
        print(m, flush=True)
        log_lines.append(str(m))

    log("=" * 78)
    log("Vision-Based Phishing Detection — end-to-end run")
    log("=" * 78)

    # ---------------- split ----------------
    S = load_index(args.index)
    cnt = Counter(s.brand for s in S)
    import random
    rng = random.Random(args.seed)
    pool_rng = random.Random(args.pool_seed)

    cands = [b for b, c in cnt.most_common(60) if c >= 80]
    pool = []
    for b in cands:
        xs = [s for s in S if s.brand == b]
        pool_rng.shuffle(xs)
        pool += xs[: args.cap]

    log(f"\n[1/6] visual dedup over {len(pool)} samples, {len(cands)} candidate brands")
    cache = Path("artifacts") / f"dupcache_p{args.pool_seed}_c{args.cap}.json"
    t0 = time.perf_counter()
    if cache.is_file():
        groups = {k: int(v) for k, v in json.loads(cache.read_text()).items()}
        missing = [s for s in pool if s.sample_id not in groups]
        if missing:
            groups = group_duplicates(pool)
            cache.write_text(json.dumps({k: int(v) for k, v in groups.items()}))
            log(f"      cache stale, regrouped in {time.perf_counter()-t0:.0f}s")
        else:
            log(f"      reused {cache}")
    else:
        groups = group_duplicates(pool)
        cache.write_text(json.dumps({k: int(v) for k, v in groups.items()}))
        log(f"      grouped in {time.perf_counter()-t0:.0f}s")

    need = args.ref + args.query
    uniq = {}
    for b in cands:
        uniq[b] = len({groups[s.sample_id] for s in pool if s.brand == b})
    brands = [b for b in cands if uniq[b] >= need][: args.brands]

    ref_s, qry_s, skipped = visual_split(pool, groups, brands,
                                         args.ref, args.query, seed=args.seed)
    log(f"      brands kept {len(brands)} (needed {need} unique renderings each)")
    log(f"      reference {len(ref_s)} | query {len(qry_s)}")
    log(f"      dropped {len(cands)-len(brands)} brands for too few unique renderings")
    log(f"      chance top-1 = {1/len(brands):.4f}")

    # ---------------- profile ----------------
    log(f"\n[2/6] Stage 1 + Stage 2 on {len(ref_s)+len(qry_s)} pages")
    t0 = time.perf_counter()
    rp = [p for p in (profile_sample(s) for s in ref_s) if p]
    qp = [p for p in (profile_sample(s) for s in qry_s) if p]
    log(f"      profiled in {time.perf_counter()-t0:.0f}s")
    log(f"      mean components/page  ref {np.mean([len(p['comps']) for p in rp]):.1f}"
        f"  query {np.mean([len(p['comps']) for p in qp]):.1f}")
    log(f"      pages with a logo     ref {sum(p['logo_patch'] is not None for p in rp)}/{len(rp)}"
        f"  query {sum(p['logo_patch'] is not None for p in qp)}/{len(qp)}")
    log(f"      pages with CSS        ref {sum(len(p['css_units'])>0 for p in rp)}/{len(rp)}"
        f"  query {sum(len(p['css_units'])>0 for p in qp)}/{len(qp)}")

    # ---------------- features ----------------
    log(f"\n[3/6] Branches A, B, C")
    enc = GlobalEncoder()
    embed_logos(rp, enc)
    embed_logos(qp, enc)
    reference = BrandReference(rp, brands, BRAND_DOMAINS)
    X, meta = build_feature_tensor(qp, reference, enc, log=log)

    np.save(out / "features.npy", X)
    json.dump({"brands": brands, "meta": meta}, open(out / "meta.json", "w"), indent=1)

    from visionphish.decide import FEATURE_NAMES
    cov = {n: float(np.mean(~np.isnan(X[..., i])))
           for i, n in enumerate(FEATURE_NAMES)}
    log(f"      channel availability: " +
        "  ".join(f"{k}={v*100:.0f}%" for k, v in cov.items()))

    # ---------------- fusion + ablation ----------------
    log(f"\n[4/6] Stage 4 fusion and ablation")
    n_q = len(qp)
    rs = np.random.RandomState(args.seed)
    perm = rs.permutation(n_q)
    fit_q, eval_q = perm[: n_q // 2], perm[n_q // 2:]
    log(f"      fusion fit on {len(fit_q)} queries, evaluated on {len(eval_q)}")

    truth = np.array([brands.index(m["brand"]) for m in meta])
    results = {}

    heads = ([("linear", Fusion)] if args.fusion == "linear"
             else [("tree", TreeFusion)] if args.fusion == "tree"
             else [("linear", Fusion), ("tree", TreeFusion)])

    for head_name, Head in heads:
        log(f"\n      --- fusion head: {head_name} ---")
        for name, use in (("M0  (A only)", {"A"}),
                          ("A+B", {"A", "B"}),
                          ("A+C", {"A", "C"}),
                          ("A+B+C (full)", {"A", "B", "C"})):
            Xm = mask_branches(X, use)

            rows_fit, y_fit, _, b_fit = flatten_for_fusion(
                Xm[fit_q], [meta[i] for i in fit_q], brands)
            fus = Head(seed=args.seed).fit(rows_fit, y_fit)

            rows_ev, y_ev, q_ev, b_ev = flatten_for_fusion(
                Xm[eval_q], [meta[i] for i in eval_q], brands)
            s_ev = fus.score(rows_ev)
            S_mat = s_ev.reshape(len(eval_q), len(brands))

            top1 = float(np.mean(np.argmax(S_mat, 1) == truth[eval_q]))
            top5 = float(np.mean([truth[eval_q][i] in np.argsort(-S_mat[i])[:5]
                                  for i in range(len(eval_q))]))

            # Calibrate T on the FITTING half, never on the scores it will judge.
            s_fit = fus.score(rows_fit)
            T = calibrate_thresholds(s_fit, b_fit, y_fit, len(brands), target_fpr=0.05)
            recs = decide(S_mat, T, brands, [meta[i]["host"] for i in eval_q],
                          BRAND_DOMAINS)
            flagged = float(np.mean([r["is_phish"] for r in recs]))
            correct_brand_flagged = float(np.mean(
                [r["is_phish"] and r["pred_brand"] == meta[i]["brand"]
                 for r, i in zip(recs, eval_q)]))

            results[f"{head_name}::{name}"] = {
                "head": head_name, "config": name,
                "top1": top1, "top5": top5,
                "flag_rate": flagged,
                "phish_with_correct_brand": correct_brand_flagged,
                "weights": fus.weights()}
            log(f"      {name:<16} top1 {top1*100:5.1f}%   top5 {top5*100:5.1f}%   "
                f"flagged {flagged*100:5.1f}%   correct-brand phish "
                f"{correct_brand_flagged*100:5.1f}%")

    # ---------------- explanation ----------------
    log(f"\n[5/6] Stage 6 deception heatmaps")
    hm_dir = out / "heatmaps"
    hm_dir.mkdir(exist_ok=True)
    import cv2
    made = 0
    for i in eval_q[:4]:
        p = qp[i]
        contrib = {c.key(): c.prominence for c in p["comps"]}
        heat = deception_heatmap(p["comps"], contrib, p["shape"])
        img = overlay_heatmap(p["rgb"], heat)
        fn = hm_dir / f"{p['brand'].replace(' ','_').replace('/','-')}_{made}.png"
        cv2.imwrite(str(fn), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        made += 1
    log(f"      wrote {made} heatmap overlays to {hm_dir}")

    # ---------------- save ----------------
    log(f"\n[6/6] writing results")
    payload = {
        "protocol": {
            "dataset": args.root,
            "brands": brands,
            "n_brands": len(brands),
            "ref_per_brand": args.ref,
            "query_per_brand": args.query,
            "n_reference": len(rp),
            "n_query": len(qp),
            "fusion_fit": int(len(fit_q)),
            "eval": int(len(eval_q)),
            "chance_top1": 1 / len(brands),
            "dedup": "visual duplicate groups, md5 + pHash<=6, split whole",
            "seed": args.seed,
        },
        "channel_availability": cov,
        "ablation": results,
    }
    (out / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
    log(f"      {out/'results.json'}")
    log(f"      {out/'run_log.txt'}")


if __name__ == "__main__":
    main()
