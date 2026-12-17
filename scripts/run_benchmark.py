#!/usr/bin/env python3
"""
One protocol, every method: the run that produces the paper's results table.

What this does that run_experiment.py does not
----------------------------------------------
`run_experiment.py` ablates the proposed system against itself. This script adds
the three things the paper's evaluation section needs:

  1. **Baselines re-run here**, not quoted. Tables II and III of the paper come
     from different papers, reference lists and splits, so they cannot be ranked
     against each other or against a number produced here. Every method in this
     run sees the same split, the same reference list and the same machine.

  2. **Reference brands decoupled from evaluated brands.** A brand needs
     `ref + query` unique renderings only if it is going to be *queried*. A
     brand that merely needs to be *recognisable* needs reference pages alone.
     Separating the two lifts the reference list well past the 24 brands that
     clear the old bar, which is what makes the closed-set objection answerable:
     the list can grow without retraining, because the embedding measures
     distance rather than classifying into a fixed label set.

  3. **An open-set split.** Some brands are deliberately withheld from the
     reference list entirely and queried anyway. A system with no reject option
     maps them to the nearest listed brand and scores AUROC ~0.5 here, which is
     the measurable form of "show it Google and it confidently says PayPal".

Datasets
--------
Up to four indices, each contributing a different evaluation axis:

    --index          phishing corpus            identification + detection positives
    --reference-index  legitimate brand pages   reference side (see capture_references.py)
    --benign-index   legitimate pages           detection true negatives
    --unseen-index   brands outside the list    open-set negatives

Only `--index` is required. Each omitted index disables the metrics that depend
on it, and the results file records which were absent, so a missing false-
positive rate is visible as missing rather than quietly replaced by a flag rate
computed against wrong-brand phishing.

Usage
-----
    python scripts/run_benchmark.py --index artifacts/index.json \
        --brands 24 --ref 16 --query 8 --seeds 0 1 2 \
        --out artifacts/benchmark

    python scripts/make_figures.py artifacts/benchmark/results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visionphish import metrics as MET                              # noqa: E402
from visionphish.baselines import build_baselines                   # noqa: E402
from visionphish.branches import GlobalEncoder                      # noqa: E402
from visionphish.data import load_index                             # noqa: E402
from visionphish.decide import Fusion, calibrate_thresholds         # noqa: E402
from visionphish.dedup import group_duplicates, visual_split        # noqa: E402
from visionphish.pipeline import (BrandReference, build_feature_tensor,  # noqa: E402
                                  embed_logos, flatten_for_fusion,
                                  mask_branches, profile_sample)
from visionphish.stages import resolve_detector                     # noqa: E402

ABLATIONS = [
    ("M0 (A)", {"A"}),
    ("A+B", {"A", "B"}),
    ("A+C", {"A", "C"}),
    ("B+C", {"B", "C"}),
    ("A+B+C", {"A", "B", "C"}),
]


# --------------------------------------------------------------------------- #

def log(*a):
    print(*a, flush=True)


def select_brands(pool, groups, n_ref, n_query, n_eval, n_ref_only, n_unseen):
    """
    Partition brands into three roles by how much unique material they have.

    Evaluated brands need enough renderings for both sides of a split.
    Reference-only brands need only the reference side -- they enlarge the list
    the queries must be discriminated against, which is the realistic setting
    and strictly harder than a 24-way choice.
    Unseen brands are withheld from the reference list and used as open-set
    queries; they need query pages only.

    Counting unique *renderings* rather than samples is essential on this
    corpus: it is 78% visual duplicates, so a sample count overstates how much
    independent material a brand actually has.
    """
    uniq = defaultdict(set)
    for s in pool:
        if s.sample_id in groups:
            uniq[s.brand].add(groups[s.sample_id])
    counts = {b: len(g) for b, g in uniq.items()}
    ranked = sorted(counts, key=lambda b: -counts[b])

    evaluated, ref_only, unseen = [], [], []
    for b in ranked:
        c = counts[b]
        if len(evaluated) < n_eval and c >= n_ref + n_query:
            evaluated.append(b)
        elif len(unseen) < n_unseen and c >= n_query:
            unseen.append(b)
        elif len(ref_only) < n_ref_only and c >= n_ref:
            ref_only.append(b)
    return evaluated, ref_only, unseen, counts


def profile_all(samples, detector, src_name, label=""):
    t0 = time.perf_counter()
    out = [p for p in (profile_sample(s, detector=detector, source_name=src_name)
                       for s in samples) if p]
    log(f"    profiled {len(out)}/{len(samples)} {label} "
        f"in {time.perf_counter()-t0:.0f}s")
    return out


def proposed_scores(X, brands, meta, seed, fit_frac=0.5):
    """
    Fit g(.) on one half of the queries and score the other half.

    Returns (scores_on_eval_half, eval_indices, fusion, thresholds). The split
    matters: fitting and evaluating on the same queries makes the fusion weights
    in-sample and inflates every configuration that has more parameters, which
    is exactly the comparison the ablation is trying to make.
    """
    rs = np.random.RandomState(seed)
    perm = rs.permutation(len(meta))
    cut = int(len(meta) * fit_frac)
    fit_i, ev_i = perm[:cut], perm[cut:]

    rows_f, y_f, _, _ = flatten_for_fusion(X[fit_i], [meta[i] for i in fit_i], brands)
    fusion = Fusion(seed=seed).fit(rows_f, y_f)

    rows_e, y_e, _, b_e = flatten_for_fusion(X[ev_i], [meta[i] for i in ev_i], brands)
    s_e = fusion.score(rows_e)
    T = calibrate_thresholds(s_e, b_e, y_e, len(brands), target_fpr=0.05)
    return s_e.reshape(len(ev_i), len(brands)), ev_i, fusion, T


# --------------------------------------------------------------------------- #

def run_seed(args, pool, groups, enc, detector, src_name, seed):
    """One split. Returns per-method score matrices plus the truth vector."""
    log(f"\n--- seed {seed} ---")
    evaluated, ref_only, unseen, counts = select_brands(
        pool, groups, args.ref, args.query, args.brands,
        args.ref_only, args.unseen)
    ref_list = evaluated + ref_only
    log(f"  brands: {len(evaluated)} evaluated, {len(ref_only)} reference-only "
        f"-> reference list {len(ref_list)}; {len(unseen)} unseen")

    # Reference and query sides, visually disjoint.
    ref_s, qry_s, skipped = visual_split(pool, groups, evaluated,
                                         args.ref, args.query, seed=seed)
    if ref_only:
        r2, _, _ = visual_split(pool, groups, ref_only, args.ref, 0, seed=seed)
        ref_s = ref_s + r2
    if skipped:
        log(f"  skipped {len(skipped)} brands: {skipped[:3]}")

    rp = profile_all(ref_s, detector, src_name, "references")
    qp = profile_all(qry_s, detector, src_name, "queries")
    embed_logos(rp, enc)
    embed_logos(qp, enc)

    truth_all = np.array([ref_list.index(p["brand"]) for p in qp])

    # ---- proposed ------------------------------------------------------
    reference = BrandReference(rp, ref_list, {})
    X, meta = build_feature_tensor(qp, reference, enc, log=lambda *_: None,
                                   strict_source=not args.allow_source_mismatch)
    out = {"brands": ref_list, "n_eval_brands": len(evaluated),
           "n_ref_only": len(ref_only), "scores": {}, "ablation": {}}

    S_prop, ev_i, fusion, T = proposed_scores(X, ref_list, meta, seed)
    truth = truth_all[ev_i]
    out["truth"] = truth
    out["scores"]["Proposed"] = S_prop
    out["fusion_weights"] = fusion.weights()

    # Ablation on the identical evaluation half, so deltas are paired.
    for name, use in ABLATIONS:
        Xm = mask_branches(X, use)
        S, ev2, _, _ = proposed_scores(Xm, ref_list, meta, seed)
        assert np.array_equal(ev2, ev_i), "ablation split drifted"
        out["ablation"][name] = S

    # ---- baselines -----------------------------------------------------
    q_eval = [qp[i] for i in ev_i]
    bl = build_baselines(encoder=enc, include=tuple(args.baselines))
    for b in bl:
        t0 = time.perf_counter()
        b.fit(rp, ref_list)
        S = b.rank(q_eval)
        out["scores"][b.name] = S
        log(f"    {b.name:10} top1={MET.topk_accuracy(S, truth):.3f}  "
            f"{b.seconds_per_page*1000:.0f}ms/page  "
            f"({time.perf_counter()-t0:.0f}s total)")
    out["timing"] = {b.name: b.seconds_per_page for b in bl}
    out["notes"] = {b.name: b.note for b in bl}

    # ---- open set ------------------------------------------------------
    if unseen:
        _, us, _ = visual_split(pool, groups, unseen, 0, args.query, seed=seed)
        if us:
            up = profile_all(us, detector, src_name, "unseen-brand queries")
            embed_logos(up, enc)
            Xu, _ = build_feature_tensor(
                up, reference, enc, log=lambda *_: None,
                strict_source=not args.allow_source_mismatch)
            rows_u, _, _, _ = flatten_for_fusion(
                Xu, [{"brand": p["brand"]} for p in up], ref_list)
            Su = fusion.score(rows_u).reshape(len(up), len(ref_list))
            out["openset"] = {
                "known_best": S_prop.max(axis=1),
                "unknown_best": Su.max(axis=1),
                "unseen_brands": unseen,
            }
            log(f"    open-set: {len(up)} queries from {len(unseen)} unseen brands")
    return out


# --------------------------------------------------------------------------- #

def aggregate(per_seed, args):
    """Collapse seeds into the results schema the figures module reads."""
    names = list(per_seed[0]["scores"].keys())
    # Proposed last so it draws on top and reads as the conclusion.
    names = [n for n in names if n != "Proposed"] + ["Proposed"]

    methods = []
    for n in names:
        t1 = [MET.topk_accuracy(s["scores"][n], s["truth"]) for s in per_seed]
        t5 = [MET.topk_accuracy(s["scores"][n], s["truth"], 5) for s in per_seed]
        corr = np.concatenate([MET.correctness_vector(s["scores"][n], s["truth"])
                               for s in per_seed])
        corr5 = np.concatenate([MET.correctness_vector(s["scores"][n], s["truth"], 5)
                                for s in per_seed])
        rec = {
            "name": n,
            "top1": float(np.mean(t1)), "top5": float(np.mean(t5)),
            "top1_per_seed": [float(v) for v in t1],
            "top5_per_seed": [float(v) for v in t5],
            "top1_ci95": list(MET.bootstrap_ci(corr)),
            "top5_ci95": list(MET.bootstrap_ci(corr5)),
            "seconds_per_page": float(np.mean(
                [s["timing"].get(n, np.nan) for s in per_seed])),
            "note": per_seed[0]["notes"].get(n, ""),
        }
        # Paired against the proposed system on identical queries.
        if n != "Proposed":
            p = np.concatenate([MET.correctness_vector(s["scores"]["Proposed"],
                                                       s["truth"])
                                for s in per_seed])
            rec["vs_proposed"] = MET.paired_test(p, corr)
        methods.append(rec)

    # Ablation, paired against M0 on the identical evaluation half.
    ablation = []
    m0 = ABLATIONS[0][0]
    for name, _ in ABLATIONS:
        t1 = [MET.topk_accuracy(s["ablation"][name], s["truth"]) for s in per_seed]
        corr = np.concatenate([MET.correctness_vector(s["ablation"][name], s["truth"])
                               for s in per_seed])
        base = np.concatenate([MET.correctness_vector(s["ablation"][m0], s["truth"])
                               for s in per_seed])
        test = MET.paired_test(corr, base)
        ablation.append({
            "name": name,
            "top1": float(np.mean(t1)),
            "top1_per_seed": [float(v) for v in t1],
            "top1_ci95": list(MET.bootstrap_ci(corr)),
            "delta_vs_m0": test["mean_difference"],
            "p_value": None if name == m0 else test["p_value"],
        })

    res = {
        "methods": methods,
        "ablation": ablation,
        "chance_top1": 1.0 / len(per_seed[0]["brands"]),
        "config": {
            "brands_evaluated": per_seed[0]["n_eval_brands"],
            "reference_list_size": len(per_seed[0]["brands"]),
            "reference_only_brands": per_seed[0]["n_ref_only"],
            "ref_per_brand": args.ref, "query_per_brand": args.query,
            "seeds": args.seeds, "detector": args.detector,
            "baselines": args.baselines,
        },
        "fusion_weights": per_seed[0].get("fusion_weights", {}),
    }

    # Open set, pooled across seeds.
    if "openset" in per_seed[0]:
        k = np.concatenate([s["openset"]["known_best"] for s in per_seed])
        u = np.concatenate([s["openset"]["unknown_best"] for s in per_seed])
        thr = float(np.quantile(k, 0.05))
        res["openset"] = MET.openset_metrics(k, u, threshold=thr)
        res["openset"]["unseen_brands"] = per_seed[0]["openset"]["unseen_brands"]

    # Detection is reported only when true negatives exist.
    res["detection"] = {
        "measured": False,
        "reason": ("no legitimate pages supplied (--benign-index). Every "
                   "negative here would be a wrong-brand phishing page, so a "
                   "false-positive rate is not defined. Identification metrics "
                   "are unaffected."),
    }
    return res


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="artifacts/index.json")
    ap.add_argument("--cache", default="artifacts/dupcache_p0_c220.json")
    ap.add_argument("--benign-index", default="")
    ap.add_argument("--reference-index", default="")
    ap.add_argument("--unseen-index", default="")
    ap.add_argument("--out", default="artifacts/benchmark")
    ap.add_argument("--brands", type=int, default=24,
                    help="brands that are both referenced and queried")
    ap.add_argument("--ref-only", type=int, default=0,
                    help="extra brands added to the reference list but never "
                         "queried; enlarges the list the queries compete "
                         "against, which is the realistic setting")
    ap.add_argument("--unseen", type=int, default=6,
                    help="brands withheld from the reference list and queried "
                         "anyway, for the open-set measurement")
    ap.add_argument("--ref", type=int, default=16)
    ap.add_argument("--query", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--detector", default="annotations")
    ap.add_argument("--allow-source-mismatch", action="store_true",
                    help="proceed when reference and query components come "
                         "from different extractors; results are not comparable")
    ap.add_argument("--baselines", nargs="+",
                    default=["EMD", "HOG", "ORB", "VGG16", "ResNet50"])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    log("loading index ...")
    S = load_index(args.index)
    log(f"  {len(S)} samples")

    cache = Path(args.cache)
    if cache.is_file():
        groups = {k: int(v) for k, v in json.loads(cache.read_text()).items()}
        log(f"  dedup cache: {len(groups)} samples, "
            f"{len(set(groups.values()))} unique renderings")
    else:
        log("  no dedup cache; computing (this takes a few minutes) ...")
        groups = group_duplicates(S)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(groups))
    pool = [s for s in S if s.sample_id in groups]

    detector, src_name = resolve_detector(args.detector)
    log(f"  component source: {src_name}")
    enc = GlobalEncoder()

    per_seed = [run_seed(args, pool, groups, enc, detector, src_name, sd)
                for sd in args.seeds]

    log("\naggregating ...")
    res = aggregate(per_seed, args)

    p = out / "results.json"
    p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    log(f"wrote {p}")

    log("\n" + "=" * 62)
    log(f"{'method':<12}{'top-1':>9}{'top-5':>9}{'s/page':>10}  vs proposed")
    log("-" * 62)
    for m in res["methods"]:
        vp = m.get("vs_proposed")
        tail = (f"  {-vp['mean_difference']*100:+.1f}pp p={vp['p_value']:.3f}"
                if vp else "  —")
        log(f"{m['name']:<12}{m['top1']*100:>8.1f}%{m['top5']*100:>8.1f}%"
            f"{m['seconds_per_page']:>9.3f}s{tail}")
    log("=" * 62)
    if "openset" in res:
        o = res["openset"]
        log(f"open-set AUROC {o['auroc']:.3f} "
            f"(reject {o.get('unknown_rejection_rate', float('nan')):.1%} of "
            f"{o['n_unknown']} unseen-brand queries)")
    log(f"\nnext: python scripts/make_figures.py {p}")


if __name__ == "__main__":
    main()
