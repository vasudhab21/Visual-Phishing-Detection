#!/usr/bin/env python3
"""
Freeze a reusable model bundle so single pages can be scored without re-running the
whole experiment.

Saves the reference side (brand profiles), the fitted fusion classifier g(.) and the
per-brand threshold vector T into one pickle that predict.py loads.

Usage:
  python scripts/build_model.py --brands 24 --ref 5
"""

import argparse
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visionphish.branches import GlobalEncoder                      # noqa: E402
from visionphish.data import load_index                             # noqa: E402
from visionphish.stages import resolve_detector                     # noqa: E402
from visionphish.decide import Fusion, calibrate_thresholds         # noqa: E402
from visionphish.dedup import visual_split                          # noqa: E402
from visionphish.pipeline import (BrandReference, build_feature_tensor,  # noqa: E402
                                  embed_logos, flatten_for_fusion,
                                  profile_sample)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_experiment import BRAND_DOMAINS                            # noqa: E402

# Keys that score_pair() actually reads. Everything else (full RGB, component
# objects) is dropped so the bundle stays small.
KEEP = ("sample_id", "brand", "signature", "comp_recs", "tree",
        "logo_emb", "css_units")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="artifacts/index.json")
    ap.add_argument("--cache", default="artifacts/dupcache_p0_c220.json")
    ap.add_argument("--out", default="artifacts/model.pkl")
    ap.add_argument("--brands", type=int, default=24)
    ap.add_argument("--ref", type=int, default=16)
    ap.add_argument("--query", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--detector", default="annotations",
                    help="component source: 'annotations' (corpus sidecar files), "
                         "'heuristic' (pixel fallback), or 'module:function' for "
                         "an external detector. Whatever is chosen here is "
                         "recorded in the bundle, and predict.py will refuse to "
                         "score against a bundle built a different way.")
    args = ap.parse_args()

    detector, src_name = resolve_detector(args.detector)
    if src_name == "annotations":
        print("NOTE: references are being built from corpus annotations.\n"
              "      A screenshot supplied to predict.py has no annotations, so it\n"
              "      must use a detector -- the two sides will not match and\n"
              "      predict.py will say so. For a deployable bundle, rebuild with\n"
              "      --detector heuristic (or a trained detector). For benchmark\n"
              "      numbers, annotations on both sides is the right choice.")

    S = load_index(args.index)
    groups = {k: int(v) for k, v in json.loads(Path(args.cache).read_text()).items()}
    pool = [s for s in S if s.sample_id in groups]
    cnt = Counter(s.brand for s in pool)

    need = args.ref + args.query
    cands = [b for b, _ in cnt.most_common(60)]
    uniq = {b: len({groups[s.sample_id] for s in pool if s.brand == b}) for b in cands}
    brands = [b for b in cands if uniq[b] >= need][: args.brands]

    ref_s, qry_s, _ = visual_split(pool, groups, brands, args.ref, args.query,
                                   seed=args.seed)
    print(f"brands {len(brands)} | reference {len(ref_s)} | fitting queries {len(qry_s)}")

    t0 = time.perf_counter()
    rp = [p for p in (profile_sample(s, detector=detector, source_name=src_name)
                      for s in ref_s) if p]
    qp = [p for p in (profile_sample(s, detector=detector, source_name=src_name)
                      for s in qry_s) if p]
    enc = GlobalEncoder()
    embed_logos(rp, enc)
    embed_logos(qp, enc)

    reference = BrandReference(rp, brands, BRAND_DOMAINS)
    X, meta = build_feature_tensor(qp, reference, enc, log=lambda *_: None)
    print(f"scored in {time.perf_counter()-t0:.0f}s")

    # Fit g(.) on one half of the queries and calibrate T on the other. Doing both
    # on all of them makes the shipped thresholds in-sample, which shows up later as
    # an over-eager "above threshold" in predict.py and the web UI.
    rs = np.random.RandomState(args.seed)
    perm = rs.permutation(len(qp))
    fit_i, cal_i = perm[: len(qp) // 2], perm[len(qp) // 2:]

    rows_f, y_f, _, _ = flatten_for_fusion(X[fit_i], [meta[i] for i in fit_i], brands)
    fusion = Fusion(seed=args.seed).fit(rows_f, y_f)

    rows_c, y_c, _, b_c = flatten_for_fusion(X[cal_i], [meta[i] for i in cal_i], brands)
    s_c = fusion.score(rows_c)
    T = calibrate_thresholds(s_c, b_c, y_c, len(brands), target_fpr=0.05)

    truth = np.array([brands.index(m["brand"]) for m in meta])
    S_cal = s_c.reshape(len(cal_i), len(brands))
    fit_top1 = float(np.mean(np.argmax(S_cal, 1) == truth[cal_i]))

    # Open-set calibration: for a known-brand query, the true-brand score should
    # beat the best wrong-brand score. The latter is also a realistic proxy for
    # what an unseen brand looks like to this closed reference list.
    cal_truth = truth[cal_i]
    known_scores = S_cal[np.arange(len(cal_i)), cal_truth]
    wrong = S_cal.copy()
    wrong[np.arange(len(cal_i)), cal_truth] = -np.inf
    unknown_scores = np.max(wrong, axis=1)
    score_floor = float(np.quantile(known_scores, 0.05))
    unknown_ceiling = float(np.quantile(unknown_scores, 0.95))
    open_set_threshold = float((score_floor + unknown_ceiling) / 2.0)
    known_margin = known_scores - unknown_scores
    open_set_margin = float(max(0.0, np.quantile(known_margin, 0.05)))

    print(f"top-1 on the held-out calibration half: {fit_top1*100:.1f}%  "
          f"(fit on {len(fit_i)} queries, calibrated on {len(cal_i)})")
    print(f"open-set score threshold: {open_set_threshold:.3f} | "
          f"minimum margin: {open_set_margin:.3f}")

    # Reference embeddings for Branch A, kept alongside the stripped profiles.
    ref_emb = enc.embed([p["cnn"] for p in rp])

    bundle = {
        "brands": brands,
        "brand_domains": BRAND_DOMAINS,
        "ref_profiles": [{k: p.get(k) for k in KEEP} for p in rp],
        "ref_emb": ref_emb,
        "ref_brands": np.array([p["brand"] for p in rp]),
        "fusion": fusion,
        "thresholds": T,
        "open_set_threshold": open_set_threshold,
        "open_set_margin": open_set_margin,
        "component_source": src_name,
        "meta": {"ref_per_brand": args.ref, "seed": args.seed,
                 "detector": args.detector,
                 "heldout_calibration_top1": fit_top1,
                 "note": "reference profiles are PHISHING pages from the corpus, "
                         "not legitimate brand pages",
                 "open_set_note": "calibrated from held-out true-brand vs best-wrong-brand scores; "
                                  "unseen-brand rejection remains indicative until an external "
                                  "unseen-brand/benign set is evaluated"},
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        pickle.dump(bundle, fh)
    print(f"wrote {out}  ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
