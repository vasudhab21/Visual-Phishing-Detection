#!/usr/bin/env python3
"""
Print the evaluation results that are already on disk. Computes nothing.

    python scripts/show_results.py

Reads artifacts/paper/paper_results.json (baselines, ablation, open set) and
artifacts/derived/derived_results.json (manipulated set) if present. To
regenerate those, run scripts/make_ablation_report.py, which takes ~12 minutes.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "artifacts" / "paper" / "paper_results.json"
DER = ROOT / "artifacts" / "derived" / "derived_results.json"

HDR = "%-11s %6s %6s %6s %8s   %s"
ROW = "%-11s %5.1f%% %5.1f%% %5.1f%% %8.3f   %s"


def main():
    if not RES.is_file():
        raise SystemExit(f"no results at {RES}\n"
                         f"run: python scripts/make_ablation_report.py")
    d = json.loads(RES.read_text())
    c = d["config"]

    print(f"\n{c['brands_evaluated']} brands evaluated | "
          f"{c['reference_list_size']}-brand reference list | "
          f"{c['ref_per_brand']} ref + {c['query_per_brand']} query per brand | "
          f"seeds {c['seeds']}")
    print(f"{c['n_queries_pooled']} pooled queries | "
          f"chance top-1 {d['chance_top1']*100:.1f}%")

    print("\nBASELINES")
    print(HDR % ("method", "top-1", "top-3", "top-5", "MRR", "vs proposed"))
    print("-" * 64)
    for m in d["methods"]:
        v = m.get("vs_proposed")
        tail = (f"{-v['mean_difference']*100:+.1f}pp  p={v['p_value']:.3f}"
                if v else "—")
        print(ROW % (m["name"], m["top1"] * 100, m["top3"] * 100,
                     m["top5"] * 100, m["mrr"], tail))

    print("\nBRANCH ABLATION")
    print(HDR % ("config", "top-1", "top-3", "top-5", "MRR", "Δ vs M0"))
    print("-" * 64)
    for a in d["ablation"]:
        tail = ("—" if a["p_value"] is None else
                f"{a['delta_vs_m0']*100:+.1f}pp  p={a['p_value']:.3f}")
        print(ROW % (a["name"], a["top1"] * 100, a["top3"] * 100,
                     a["top5"] * 100, a["mrr"], tail))

    if "openset" in d:
        o = d["openset"]
        print("\nOPEN SET")
        print("-" * 64)
        print(f"AUROC {o['auroc']:.3f} over {o['n_unknown']} unseen-brand "
              f"queries vs {o['n_known']} known")
        print(f"rejects {o['unknown_rejection_rate']*100:.1f}% of unseen, "
              f"accepts {o['known_acceptance_rate']*100:.1f}% of known")

    if DER.is_file():
        r = json.loads(DER.read_text())["results"]
        m, base = r["manipulated"], r["manipulated"]["clean"]
        print("\nMANIPULATED SET")
        print("-" * 64)
        for k in ["clean", "logo_removal", "colour_shift", "rescale",
                  "logo_perturb"]:
            delta = "" if k == "clean" else f"  {(m[k]-base)*100:+.1f}"
            print(f"{k:<16} {m[k]*100:5.1f}%{delta}")
        h = r["held_out"]
        print(f"\nheld-out brands  {h['held_out_top1']*100:.1f}%  "
              f"(fitted brands {h['fitted_brands_top1']*100:.1f}%)")
    print()


if __name__ == "__main__":
    main()
