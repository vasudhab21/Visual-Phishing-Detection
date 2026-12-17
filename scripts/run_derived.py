#!/usr/bin/env python3
"""
The two derived evaluation sets from Table IV.

  held-out split    Fusion is fitted on one set of brands and evaluated on brands it
                    has never seen, simulating unseen targets. Tests whether the
                    branch combination generalises or has merely memorised which
                    channel works for which brand.

  manipulated set   Scripted transformations applied to query screenshots, following
                    the evasion families catalogued in ref [20]: logo removal, logo
                    perturbation, colour shift, and rescaling. Measures how far
                    accuracy falls under each.

Neither is an independent source of data — both are derived from the corpus already
in use, so they test robustness and generalisation, not coverage.

Usage:
  python scripts/run_derived.py --brands 24 --ref 4 --query 12
"""

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visionphish.branches import GlobalEncoder                       # noqa: E402
from visionphish.data import load_index                              # noqa: E402
from visionphish.decide import FEATURE_NAMES, Fusion                 # noqa: E402
from visionphish.dedup import visual_split                           # noqa: E402
from visionphish.pipeline import (BrandReference, build_feature_tensor,  # noqa: E402
                                  embed_logos, flatten_for_fusion,
                                  profile_sample)
from visionphish.stages import stage1, stage2, build_signature, _degrade  # noqa: E402


# --------------------------------------------------------------------------- #
# manipulations, following the evasion families in ref [20]
# --------------------------------------------------------------------------- #

def manip_logo_removal(rgb, comps):
    """Paint out the detected logo. The simplest real-world evasion, and the one
    ref [20] found attackers actually use: delete the logo from the screenshot."""
    out = rgb.copy()
    for c in comps:
        if c.ctype != "logo":
            continue
        x1, y1, x2, y2 = (int(v) for v in c.box)
        patch = out[y1:y2, x1:x2]
        if patch.size:
            # Fill with the page's local background rather than flat white, so the
            # result still looks like a page instead of an obvious hole.
            border = np.concatenate([out[max(0, y1-3):y1, x1:x2].reshape(-1, 3),
                                     out[y2:y2+3, x1:x2].reshape(-1, 3)]) \
                if y1 >= 3 and y2 + 3 < out.shape[0] else patch.reshape(-1, 3)
            fill = np.median(border, axis=0) if border.size else np.array([255, 255, 255])
            out[y1:y2, x1:x2] = fill.astype(np.uint8)
    return out


def manip_logo_perturb(rgb, comps, eps=16):
    """Additive noise confined to the logo region — the perturbation-based family."""
    out = rgb.copy().astype(np.int16)
    rng = np.random.RandomState(0)
    for c in comps:
        if c.ctype != "logo":
            continue
        x1, y1, x2, y2 = (int(v) for v in c.box)
        region = out[y1:y2, x1:x2]
        if region.size:
            out[y1:y2, x1:x2] = region + rng.randint(-eps, eps + 1, region.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def manip_colour_shift(rgb, shift=18):
    """Hue rotation across the whole page — the 'colour edit' family."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + shift) % 180
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)


def manip_rescale(rgb, factor=0.65):
    """Downscale and restore — tests tolerance to rendering-scale drift."""
    h, w = rgb.shape[:2]
    small = cv2.resize(rgb, (max(8, int(w * factor)), max(8, int(h * factor))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


MANIPULATIONS = {
    "logo_removal": lambda rgb, c: manip_logo_removal(rgb, c),
    "logo_perturb": lambda rgb, c: manip_logo_perturb(rgb, c),
    "colour_shift": lambda rgb, c: manip_colour_shift(rgb),
    "rescale": lambda rgb, c: manip_rescale(rgb),
}


def reprofile(profile, new_rgb):
    """Rebuild the view-dependent parts of a profile after a manipulation.

    Component boxes are kept: the manipulation changes pixels, not layout, which is
    what an attacker editing a rendered page would do. Patches, signature and the CNN
    view are all recomputed from the altered image.
    """
    from visionphish.branches import phash64, build_tree
    h, w = new_rgb.shape[:2]
    cnn = cv2.resize(new_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    small = _degrade(cv2.resize(new_rgb, (64, 64), interpolation=cv2.INTER_LANCZOS4))

    comps = []
    for c in profile["comps"]:
        import copy
        c2 = copy.copy(c)
        x1, y1, x2, y2 = (int(v) for v in c.box)
        c2.patch = new_rgb[y1:y2, x1:x2]
        comps.append(c2)

    p = dict(profile)
    p["rgb"] = new_rgb
    p["cnn"] = cnn
    p["signature"] = build_signature(small, 100)
    p["comps"] = comps
    p["comp_recs"] = [{"ctype": c.ctype, "hash": phash64(c.patch), "key": c.key()}
                      for c in comps[:48]]
    p["tree"] = build_tree(comps, max_nodes=48)
    logos = [c for c in comps if c.ctype == "logo"]
    p["logo_patch"] = logos[0].patch if logos else None
    return p


# --------------------------------------------------------------------------- #

def top1(S_mat, truth_idx):
    return float(np.mean(np.argmax(S_mat, 1) == truth_idx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="artifacts/index.json")
    ap.add_argument("--cache", default="artifacts/dupcache_p0_c220.json")
    ap.add_argument("--out", default="artifacts/derived")
    ap.add_argument("--brands", type=int, default=24)
    ap.add_argument("--ref", type=int, default=4)
    ap.add_argument("--query", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(m=""):
        print(m, flush=True)
        log.append(str(m))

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
    say("=" * 74)
    say("Derived evaluation sets (Table IV)")
    say("=" * 74)
    say(f"brands {len(brands)} | reference {len(ref_s)} | query {len(qry_s)}")

    t0 = time.perf_counter()
    rp = [p for p in (profile_sample(s) for s in ref_s) if p]
    qp = [p for p in (profile_sample(s) for s in qry_s) if p]
    enc = GlobalEncoder()
    embed_logos(rp, enc)
    embed_logos(qp, enc)
    reference = BrandReference(rp, brands, {})
    X, meta = build_feature_tensor(qp, reference, enc, log=lambda *_: None)
    truth = np.array([brands.index(m["brand"]) for m in meta])
    say(f"profiled + scored in {time.perf_counter()-t0:.0f}s")

    results = {}

    # ---------------- held-out brand split ----------------
    say("\n--- held-out brand split: fusion never sees the evaluation brands ---")
    rng = random.Random(args.seed)
    order = list(range(len(brands)))
    rng.shuffle(order)
    n_hold = max(4, len(brands) // 4)
    hold = set(order[:n_hold])
    fit_b = [i for i in range(len(brands)) if i not in hold]

    fit_q = [i for i in range(len(qp)) if truth[i] not in hold]
    ev_q = [i for i in range(len(qp)) if truth[i] in hold]
    say(f"  fit brands {len(fit_b)} ({len(fit_q)} queries) | "
        f"held-out brands {len(hold)} ({len(ev_q)} queries)")
    say(f"  held out: {', '.join(brands[i] for i in sorted(hold))}")

    rows_f, y_f, _, _ = flatten_for_fusion(X[fit_q], [meta[i] for i in fit_q], brands)
    fus = Fusion(seed=args.seed).fit(rows_f, y_f)
    rows_e, _, _, _ = flatten_for_fusion(X[ev_q], [meta[i] for i in ev_q], brands)
    S_held = fus.score(rows_e).reshape(len(ev_q), len(brands))
    held_acc = top1(S_held, truth[ev_q])

    # in-distribution control: same fusion, queries from the brands it was fitted on
    ctrl = fit_q[: len(ev_q)]
    rows_c, _, _, _ = flatten_for_fusion(X[ctrl], [meta[i] for i in ctrl], brands)
    S_ctrl = fus.score(rows_c).reshape(len(ctrl), len(brands))
    ctrl_acc = top1(S_ctrl, truth[ctrl])

    say(f"  top-1 on fitted brands   {ctrl_acc*100:5.1f}%")
    say(f"  top-1 on held-out brands {held_acc*100:5.1f}%   "
        f"(Δ {100*(held_acc-ctrl_acc):+.1f})")
    results["held_out"] = {"fitted_brands_top1": ctrl_acc,
                           "held_out_top1": held_acc,
                           "n_held_brands": len(hold),
                           "held_brands": [brands[i] for i in sorted(hold)]}

    # ---------------- manipulated set ----------------
    say("\n--- manipulated set: evasion families from ref [20] ---")
    rs = np.random.RandomState(args.seed)
    perm = rs.permutation(len(qp))
    fq, eq = perm[: len(qp) // 2], perm[len(qp) // 2:]
    rows_f, y_f, _, _ = flatten_for_fusion(X[fq], [meta[i] for i in fq], brands)
    fus2 = Fusion(seed=args.seed).fit(rows_f, y_f)

    rows_e, _, _, _ = flatten_for_fusion(X[eq], [meta[i] for i in eq], brands)
    base = top1(fus2.score(rows_e).reshape(len(eq), len(brands)), truth[eq])
    say(f"  {'clean (baseline)':<18}{base*100:6.1f}%")
    results["manipulated"] = {"clean": base}

    eval_profiles = [qp[i] for i in eq]
    for name, fn in MANIPULATIONS.items():
        t0 = time.perf_counter()
        mp = [reprofile(p, fn(p["rgb"], p["comps"])) for p in eval_profiles]
        embed_logos(mp, enc)
        Xm, mmeta = build_feature_tensor(mp, reference, enc, log=lambda *_: None)
        rows_m, _, _, _ = flatten_for_fusion(Xm, mmeta, brands)
        acc = top1(fus2.score(rows_m).reshape(len(mp), len(brands)), truth[eq])
        say(f"  {name:<18}{acc*100:6.1f}%   Δ {100*(acc-base):+6.1f}   "
            f"({time.perf_counter()-t0:.0f}s)")
        results["manipulated"][name] = acc

    payload = {"protocol": {"brands": brands, "n_brands": len(brands),
                            "ref": args.ref, "query": args.query, "seed": args.seed},
               "results": results}
    (out / "derived_results.json").write_text(json.dumps(payload, indent=2))
    (out / "derived_log.txt").write_text("\n".join(log))
    say(f"\nwrote {out/'derived_results.json'}")


if __name__ == "__main__":
    main()
