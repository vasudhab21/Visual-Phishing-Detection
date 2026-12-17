#!/usr/bin/env python3
"""
Render the paper's figures from a results JSON, and print the LaTeX tables.

    python scripts/make_figures.py artifacts/benchmark/results.json
    python scripts/make_figures.py artifacts/benchmark/results.json --outdir figs

Figures that the results do not support are skipped with a message naming the
experiment that would produce them, rather than drawn from defaults.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visionphish import figures as F     # noqa: E402


def latex_baseline_table(res: dict) -> str:
    """Table: every method under one protocol. Paste straight into the paper."""
    cfg = res.get("config", {})
    rows = []
    for m in res["methods"]:
        ci = m.get("top1_ci95") or [float("nan")] * 2
        vp = m.get("vs_proposed")
        sig = ""
        if vp:
            sig = (f"{-vp['mean_difference']*100:+.1f}"
                   + ("$^{*}$" if vp["p_value"] < 0.05 else ""))
        rows.append(
            f"{m['name']} & {m['top1']*100:.1f} & "
            f"[{ci[0]*100:.1f}, {ci[1]*100:.1f}] & "
            f"{m['top5']*100:.1f} & {m['seconds_per_page']:.3f} & {sig} \\\\")

    return "\n".join([
        r"\begin{table}[t]",
        r"\caption{Brand identification under a single protocol. "
        f"{cfg.get('reference_list_size','?')} reference brands, "
        f"{cfg.get('ref_per_brand','?')} reference pages per brand, "
        f"{len(cfg.get('seeds',[]))} split seeds. Intervals are 95\\% "
        r"bootstrap over queries. The final column is the paired difference "
        r"from the proposed system; $^{*}$ marks $p<0.05$.}",
        r"\label{tab:baselines}",
        r"\centering",
        r"\begin{tabular}{lrcrrr}",
        r"\hline",
        r"Method & Top-1 & 95\% CI & Top-5 & s/page & $\Delta$ vs ours \\",
        r"\hline",
        *rows,
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ])


def latex_ablation_table(res: dict) -> str:
    rows = []
    for a in res["ablation"]:
        ci = a.get("top1_ci95") or [float("nan")] * 2
        p = a.get("p_value")
        pstr = "---" if p is None else (f"{p:.3f}" + ("$^{*}$" if p < 0.05 else ""))
        rows.append(f"{a['name']} & {a['top1']*100:.1f} & "
                    f"[{ci[0]*100:.1f}, {ci[1]*100:.1f}] & "
                    f"{a['delta_vs_m0']*100:+.1f} & {pstr} \\\\")
    return "\n".join([
        r"\begin{table}[t]",
        r"\caption{Branch ablation. Every configuration is evaluated on an "
        r"identical split, so the difference from M0 is paired and the test is "
        r"a paired permutation test over per-query outcomes.}",
        r"\label{tab:ablation}",
        r"\centering",
        r"\begin{tabular}{lrcrr}",
        r"\hline",
        r"Config & Top-1 & 95\% CI & $\Delta$ vs M0 & $p$ \\",
        r"\hline",
        *rows,
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--outdir", default="")
    ap.add_argument("--fmt", nargs="+", default=["pdf", "png"])
    args = ap.parse_args()

    p = Path(args.results)
    if not p.is_file():
        sys.exit(f"results not found: {p}\nRun scripts/run_benchmark.py first.")
    res = json.loads(p.read_text())

    outdir = Path(args.outdir) if args.outdir else p.parent / "figures"
    print(f"figures -> {outdir}")
    F.save_all(res, outdir, fmts=tuple(args.fmt))

    tex = outdir / "tables.tex"
    parts = [latex_baseline_table(res), "", latex_ablation_table(res)]
    tex.write_text("\n".join(parts), encoding="utf-8")
    print(f"\ntables -> {tex}")
    print("\n" + "\n".join(parts))


if __name__ == "__main__":
    main()
