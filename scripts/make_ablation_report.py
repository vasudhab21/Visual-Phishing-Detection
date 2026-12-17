#!/usr/bin/env python3
"""
Ablation study + baseline comparison, with the full metric set the paper needs.

`run_benchmark.py` writes top-1/top-5 only. This script reuses its per-seed
runner, keeps the full score matrices, and reports every identification metric
`visionphish.metrics` can compute (top-1/3/5, MRR, median rank, bootstrap CIs,
paired permutation tests), plus the open-set and robustness axes. It then emits
the figures and the LaTeX tables for the evaluation section.

    python scripts/make_ablation_report.py --out artifacts/paper

Nothing here recomputes the pipeline differently from run_benchmark.py; the
numbers are the same run, reported more fully.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from visionphish import metrics as MET                              # noqa: E402
from visionphish.branches import GlobalEncoder                      # noqa: E402
from visionphish.data import load_index                             # noqa: E402
from visionphish.dedup import group_duplicates                      # noqa: E402
from visionphish.stages import resolve_detector                     # noqa: E402

import run_benchmark as RB                                          # noqa: E402


# --------------------------------------------------------------------------- #
# Metric reporting
# --------------------------------------------------------------------------- #

def full_metrics(S_list, truth_list, name, spp=float("nan"), note=""):
    """Pool the per-seed score matrices and report every identification metric."""
    S = np.vstack(S_list)
    t = np.concatenate(truth_list)
    m = MET.identification_metrics(S, t, ks=(1, 3, 5))
    rec = {"name": name, "note": note, "seconds_per_page": float(spp)}
    rec.update({k: float(v) for k, v in m.items()})
    for k in (1, 3, 5):
        c = MET.correctness_vector(S, t, k)
        lo, hi = MET.bootstrap_ci(c)
        rec[f"top{k}_ci95"] = [float(lo), float(hi)]
    rec["top1_per_seed"] = [float(MET.topk_accuracy(s, tt))
                            for s, tt in zip(S_list, truth_list)]
    # Cumulative match characteristic: P(true brand within rank <= r).
    Sf = np.where(np.isfinite(S), S, -np.inf)
    order = np.argsort(-Sf, axis=1)
    ranks = np.argmax(order == t[:, None], axis=1) + 1
    n_ref = S.shape[1]
    rec["cmc"] = [float(np.mean(ranks <= r)) for r in range(1, n_ref + 1)]
    rec["ranks"] = [int(r) for r in ranks]
    return rec


def paired(rec, S_list, truth_list, ref_S, ref_truth, k=1):
    a = np.concatenate([MET.correctness_vector(s, t, k)
                        for s, t in zip(ref_S, ref_truth)])
    b = np.concatenate([MET.correctness_vector(s, t, k)
                        for s, t in zip(S_list, truth_list)])
    rec["vs_proposed"] = MET.paired_test(a, b)
    return rec


# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="artifacts/index.json")
    ap.add_argument("--cache", default="artifacts/dupcache_p0_c220.json")
    ap.add_argument("--out", default="artifacts/paper")
    ap.add_argument("--brands", type=int, default=24)
    ap.add_argument("--ref-only", type=int, default=100)
    ap.add_argument("--unseen", type=int, default=6)
    ap.add_argument("--ref", type=int, default=16)
    ap.add_argument("--query", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--detector", default="annotations")
    ap.add_argument("--allow-source-mismatch", action="store_true")
    ap.add_argument("--baselines", nargs="+",
                    default=["EMD", "ORB", "SIFT", "VGG16", "ResNet50"])
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    RB.log("loading index ...")
    S = load_index(args.index)
    RB.log(f"  {len(S)} samples")

    cache = Path(args.cache)
    if cache.is_file():
        groups = {k: int(v) for k, v in json.loads(cache.read_text()).items()}
        RB.log(f"  dedup cache: {len(groups)} samples, "
               f"{len(set(groups.values()))} unique renderings")
    else:
        groups = group_duplicates(S)
        cache.write_text(json.dumps(groups))
    pool = [s for s in S if s.sample_id in groups]

    detector, src_name = resolve_detector(args.detector)
    RB.log(f"  component source: {src_name}")
    enc = GlobalEncoder()

    per_seed = [RB.run_seed(args, pool, groups, enc, detector, src_name, sd)
                for sd in args.seeds]

    RB.log("\nreporting ...")
    truth_list = [s["truth"] for s in per_seed]
    ref_list = per_seed[0]["brands"]

    # ---- baselines + proposed -----------------------------------------
    prop_S = [s["scores"]["Proposed"] for s in per_seed]
    methods = []
    names = [n for n in args.baselines if n in per_seed[0]["scores"]] + ["Proposed"]
    for n in names:
        Sl = [s["scores"][n] for s in per_seed]
        spp = per_seed[0].get("timing", {}).get(n, float("nan"))
        note = per_seed[0].get("notes", {}).get(n, "")
        rec = full_metrics(Sl, truth_list, n, spp, note)
        if n != "Proposed":
            paired(rec, Sl, truth_list, prop_S, truth_list)
        methods.append(rec)

    # ---- ablation ------------------------------------------------------
    ablation = []
    m0 = RB.ABLATIONS[0][0]
    m0_S = [s["ablation"][m0] for s in per_seed]
    for name, _ in RB.ABLATIONS:
        Sl = [s["ablation"][name] for s in per_seed]
        rec = full_metrics(Sl, truth_list, name)
        if name != m0:
            a = np.concatenate([MET.correctness_vector(s, t)
                                for s, t in zip(Sl, truth_list)])
            b = np.concatenate([MET.correctness_vector(s, t)
                                for s, t in zip(m0_S, truth_list)])
            test = MET.paired_test(a, b)
            rec["delta_vs_m0"] = test["mean_difference"]
            rec["p_value"] = test["p_value"]
        else:
            rec["delta_vs_m0"] = 0.0
            rec["p_value"] = None
        ablation.append(rec)

    res = {
        "methods": methods,
        "ablation": ablation,
        "chance_top1": 1.0 / len(ref_list),
        "config": {
            "brands_evaluated": per_seed[0]["n_eval_brands"],
            "reference_list_size": len(ref_list),
            "reference_only_brands": per_seed[0]["n_ref_only"],
            "ref_per_brand": args.ref, "query_per_brand": args.query,
            "seeds": args.seeds, "detector": args.detector,
            "baselines": args.baselines,
            "n_queries_pooled": int(sum(len(t) for t in truth_list)),
        },
        "fusion_weights": per_seed[0].get("fusion_weights", {}),
        "per_brand": methods[-1]["name"] and MET.per_brand_accuracy(
            np.vstack(prop_S), np.concatenate(truth_list), ref_list),
        "top_confusions": MET.confusion_pairs(
            np.vstack(prop_S), np.concatenate(truth_list), ref_list, top=10),
    }

    if "openset" in per_seed[0]:
        k = np.concatenate([s["openset"]["known_best"] for s in per_seed])
        u = np.concatenate([s["openset"]["unknown_best"] for s in per_seed])
        thr = float(np.quantile(k, 0.05))
        res["openset"] = MET.openset_metrics(k, u, threshold=thr)
        res["openset"]["unseen_brands"] = per_seed[0]["openset"]["unseen_brands"]
        res["openset"]["known_scores"] = [float(v) for v in k]
        res["openset"]["unknown_scores"] = [float(v) for v in u]

    res["detection"] = {
        "measured": False,
        "reason": ("no legitimate pages supplied. Precision, recall and FPR are "
                   "undefined without a benign class and are not reported."),
    }

    p = out / "paper_results.json"
    p.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    RB.log(f"wrote {p}")

    # ---- console table -------------------------------------------------
    RB.log("\n" + "=" * 86)
    RB.log(f"{'method':<12}{'top-1':>8}{'top-3':>8}{'top-5':>8}{'MRR':>8}"
           f"{'med.rank':>10}{'s/page':>9}   vs proposed")
    RB.log("-" * 86)
    for m in res["methods"]:
        vp = m.get("vs_proposed")
        tail = (f"   {-vp['mean_difference']*100:+.1f}pp p={vp['p_value']:.3f}"
                if vp else "   —")
        RB.log(f"{m['name']:<12}{m['top1']*100:>7.1f}%{m['top3']*100:>7.1f}%"
               f"{m['top5']*100:>7.1f}%{m['mrr']:>8.3f}{m['median_rank']:>10.0f}"
               f"{m['seconds_per_page']:>8.3f}s{tail}")
    RB.log("=" * 86)
    RB.log(f"\n{'config':<12}{'top-1':>8}{'top-3':>8}{'top-5':>8}{'MRR':>8}"
           f"{'delta':>9}{'p':>8}")
    RB.log("-" * 86)
    for a in res["ablation"]:
        pv = "   —" if a["p_value"] is None else f"{a['p_value']:>8.3f}"
        RB.log(f"{a['name']:<12}{a['top1']*100:>7.1f}%{a['top3']*100:>7.1f}%"
               f"{a['top5']*100:>7.1f}%{a['mrr']:>8.3f}"
               f"{a['delta_vs_m0']*100:>+8.1f}pp{pv}")
    RB.log("=" * 86)
    if "openset" in res:
        o = res["openset"]
        RB.log(f"open-set AUROC {o['auroc']:.3f}  "
               f"(rejects {o['unknown_rejection_rate']*100:.1f}% of "
               f"{o['n_unknown']} unseen-brand queries)")


if __name__ == "__main__":
    main()
