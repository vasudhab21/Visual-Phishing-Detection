#!/usr/bin/env python3
"""
Figures for the evaluation section, from artifacts/paper/paper_results.json.

    python scripts/make_paper_figures.py

Writes PDF (for LaTeX) and PNG (for preview) into artifacts/paper/figures/,
plus tables.tex with the baseline, ablation and dataset tables.

Palette: validated colourblind-safe categorical order (OKLab adjacent-pair
separation checked for protan/deutan/tritan). Every bar is also directly
labelled, so identity never rests on colour alone.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]

# Validated categorical order — do not cycle, do not reorder.
PALETTE = ["#2166ac", "#b06800", "#a64fa6", "#1b7f5f", "#4d4d9e", "#8a3324"]
INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#d8d8d4"
SURFACE = "#fcfcfb"
ONE = "#2166ac"          # single-series charts
ACCENT = "#8a3324"       # the proposed system / the alarming bar

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.6,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.bbox": "tight",
    "savefig.dpi": 400,
})

COL = 3.45      # IEEE single column, inches
WIDE = 7.16     # IEEE double column


def despine(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)
    ax.tick_params(length=2.5, color=MUTED, labelcolor=INK)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  {name}.pdf / .png")


# --------------------------------------------------------------------------- #

def fig_baselines(res, out):
    """Top-1 with 95% CI. The headline comparison."""
    ms = res["methods"]
    names = [m["name"] for m in ms]
    top1 = np.array([m["top1"] for m in ms]) * 100
    lo = np.array([m["top1_ci95"][0] for m in ms]) * 100
    hi = np.array([m["top1_ci95"][1] for m in ms]) * 100
    chance = res["chance_top1"] * 100

    order = np.argsort(top1)
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    y = np.arange(len(order))
    for i, oi in enumerate(order):
        c = ACCENT if names[oi] == "Proposed" else PALETTE[oi % len(PALETTE)]
        ax.barh(i, top1[oi], height=0.68, color=c,
                edgecolor=SURFACE, linewidth=1.0, zorder=3)
        ax.plot([lo[oi], hi[oi]], [i, i], color=INK, lw=1.0, zorder=4,
                solid_capstyle="butt")
        ax.text(hi[oi] + 2.0, i, f"{top1[oi]:.1f}", va="center",
                ha="left", fontsize=7.5, color=INK, zorder=5)

    # The chance line is drawn but not labelled in-axes: the caption states it,
    # and a label here collides with the top bar at column width.
    ax.axvline(chance, color=MUTED, ls=(0, (2, 2)), lw=0.8, zorder=2)
    ax.set_yticks(y, [names[i] for i in order])
    ax.set_xlabel("Top-1 brand identification (%)")
    ax.set_xlim(0, 78)
    ax.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    despine(ax)
    save(fig, out, "fig_baseline_top1")


def fig_cmc(res, out):
    """Cumulative match characteristic: P(true brand within rank r)."""
    ms = res["methods"]
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    rmax = 10
    ends = []
    for i, m in enumerate(ms):
        c = ACCENT if m["name"] == "Proposed" else PALETTE[i % len(PALETTE)]
        lw = 1.8 if m["name"] == "Proposed" else 1.1
        cmc = np.array(m["cmc"][:rmax]) * 100
        ax.plot(np.arange(1, len(cmc) + 1), cmc, color=c, lw=lw,
                marker="o", ms=3, zorder=3 + (m["name"] == "Proposed"))
        ends.append([cmc[-1], m["name"], c])

    # Spread end labels so they never overlap (min 3.2 pts of data space).
    ends.sort(key=lambda e: e[0])
    for j in range(1, len(ends)):
        if ends[j][0] - ends[j - 1][0] < 3.2:
            ends[j][0] = ends[j - 1][0] + 3.2
    for yv, nm, c in ends:
        ax.text(rmax + 0.35, yv, nm, fontsize=6.5, color=c, va="center")
    ax.set_xlabel("rank $r$")
    ax.set_ylabel("true brand within rank $r$ (%)")
    ax.set_xlim(0.8, rmax + 3.2)
    ax.set_ylim(30, 100)
    ax.set_xticks(range(1, rmax + 1))
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    despine(ax)
    save(fig, out, "fig_cmc")


def fig_accuracy_runtime(res, out):
    """Accuracy against cost. The deployment argument."""
    ms = [m for m in res["methods"] if np.isfinite(m["seconds_per_page"])]
    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for i, m in enumerate(ms):
        c = PALETTE[i % len(PALETTE)]
        ax.scatter(m["seconds_per_page"] * 1000, m["top1"] * 100, s=42,
                   color=c, edgecolor=SURFACE, linewidth=1.0, zorder=3)
        ax.annotate(m["name"], (m["seconds_per_page"] * 1000, m["top1"] * 100),
                    textcoords="offset points", xytext=(0, 7), ha="center",
                    fontsize=6.8, color=INK)
    prop = [m for m in res["methods"] if m["name"] == "Proposed"][0]
    ax.axhline(prop["top1"] * 100, color=ACCENT, ls=(0, (3, 2)), lw=0.9, zorder=2)
    ax.text(ax.get_xlim()[0], prop["top1"] * 100 + 1.2,
            f"  Proposed {prop['top1']*100:.1f}%", fontsize=6.8, color=ACCENT)
    ax.set_xscale("log")
    xs = [m["seconds_per_page"] * 1000 for m in ms]
    ax.set_xlim(min(xs) * 0.62, max(xs) * 1.75)
    ax.set_xlabel("matching time per page (ms, log scale)")
    ax.set_ylabel("Top-1 (%)")
    ax.set_ylim(28, 70)
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    despine(ax)
    save(fig, out, "fig_accuracy_runtime")


def fig_ablation(res, out):
    """Paired branch ablation with significance."""
    ab = res["ablation"]
    names = [a["name"] for a in ab]
    top1 = np.array([a["top1"] for a in ab]) * 100
    lo = np.array([a["top1_ci95"][0] for a in ab]) * 100
    hi = np.array([a["top1_ci95"][1] for a in ab]) * 100

    fig, ax = plt.subplots(figsize=(COL, 2.5))
    x = np.arange(len(names))
    for i, a in enumerate(ab):
        sig = a["p_value"] is not None and a["p_value"] < 0.05
        c = ONE if sig else "#9aa6b2"
        if a["name"] == "M0 (A)":
            c = MUTED
        ax.bar(i, top1[i], width=0.66, color=c, edgecolor=SURFACE,
               linewidth=1.0, zorder=3)
        ax.plot([i, i], [lo[i], hi[i]], color=INK, lw=1.0, zorder=4)
        ax.text(i, hi[i] + 1.4, f"{top1[i]:.1f}", ha="center", fontsize=7.2,
                color=INK, zorder=5)
        if a["p_value"] is not None:
            d = a["delta_vs_m0"] * 100
            star = "*" if sig else ""
            ax.text(i, 4, f"{d:+.1f}{star}", ha="center", fontsize=6.8,
                    color=INK if sig else MUTED, zorder=5)
    ax.axhline(top1[0], color=MUTED, ls=(0, (2, 2)), lw=0.8, zorder=2)
    ax.set_xticks(x, names, rotation=12)
    ax.set_ylabel("Top-1 (%)")
    ax.set_ylim(0, 78)
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    # The "Δ vs M0 / * p<0.05" key lives in the LaTeX caption: in-axes it
    # collides with the tallest bar's value label at column width.
    despine(ax)
    save(fig, out, "fig_ablation")


def fig_openset(res, out):
    """Where the system actually fails: unseen brands are not rejected."""
    o = res.get("openset")
    if not o:
        return
    k = np.array(o["known_scores"])
    u = np.array(o["unknown_scores"])
    thr = o["threshold"]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(WIDE * 0.72, 2.3),
                                  gridspec_kw={"width_ratios": [1.25, 1]})
    # Densities, not counts: the two classes have different n (288 vs 144).
    bins = np.linspace(min(k.min(), u.min()), max(k.max(), u.max()), 26)
    ax.hist(k, bins=bins, density=True, color=ONE, alpha=0.30,
            zorder=3, edgecolor="none")
    ax.hist(k, bins=bins, density=True, histtype="step", color=ONE,
            lw=1.4, zorder=4, label="listed brand")
    ax.hist(u, bins=bins, density=True, color=ACCENT, alpha=0.26,
            zorder=3, edgecolor="none")
    ax.hist(u, bins=bins, density=True, histtype="step", color=ACCENT,
            lw=1.4, ls=(0, (3, 1.5)), zorder=4, label="unseen brand")
    ax.axvline(thr, color=INK, ls=(0, (3, 2)), lw=1.0, zorder=5)
    ax.annotate("reject threshold", xy=(thr, ax.get_ylim()[1] * 0.80),
                xytext=(0.20, ax.get_ylim()[1] * 0.92), fontsize=6.5,
                color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    ax.set_xlabel("best fused score $\\max_r s(q,r)$")
    ax.set_ylabel("density")
    ax.legend(frameon=False, loc="upper right")
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    despine(ax)

    # ROC for the known/unknown decision.
    y = np.concatenate([np.ones_like(k), np.zeros_like(u)])
    s = np.concatenate([k, u])
    order = np.argsort(-s)
    y = y[order]
    tpr = np.cumsum(y) / y.sum()
    fpr = np.cumsum(1 - y) / (1 - y).sum()
    ax2.plot([0, 1], [0, 1], color=MUTED, ls=(0, (2, 2)), lw=0.8, zorder=2)
    ax2.plot(np.r_[0, fpr], np.r_[0, tpr], color=ACCENT, lw=1.6, zorder=3)
    ax2.set_xlabel("unseen-brand acceptance")
    ax2.set_ylabel("listed-brand acceptance")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.text(0.52, 0.12, f"AUROC {o['auroc']:.3f}", fontsize=8, color=ACCENT)
    ax2.grid(True, color=GRID, lw=0.5, zorder=0)
    ax2.set_axisbelow(True)
    despine(ax2)
    save(fig, out, "fig_openset")


def fig_robustness(out, derived):
    """Manipulated set: the logo dependency, measured."""
    if not derived.exists():
        return
    d = json.loads(derived.read_text())["results"]["manipulated"]
    label = {"clean": "clean", "logo_removal": "logo removal",
             "logo_perturb": "logo perturb\n($\\epsilon$=16)",
             "colour_shift": "colour shift", "rescale": "rescale"}
    keys = ["clean", "logo_removal", "colour_shift", "rescale", "logo_perturb"]
    vals = np.array([d[k] for k in keys]) * 100
    base = d["clean"] * 100

    fig, ax = plt.subplots(figsize=(COL, 2.4))
    for i, k in enumerate(keys):
        c = MUTED if k == "clean" else (ACCENT if vals[i] < base - 20 else ONE)
        ax.bar(i, vals[i], width=0.66, color=c, edgecolor=SURFACE,
               linewidth=1.0, zorder=3)
        ax.text(i, vals[i] + 1.6, f"{vals[i]:.1f}", ha="center", fontsize=7.2,
                color=INK, zorder=5)
        if k != "clean":
            ax.text(i, 3, f"{vals[i]-base:+.1f}", ha="center", fontsize=6.8,
                    color=INK, zorder=5)
    ax.axhline(base, color=MUTED, ls=(0, (2, 2)), lw=0.8, zorder=2)
    ax.set_xticks(range(len(keys)), [label[k] for k in keys], fontsize=6.6)
    ax.set_ylabel("Top-1 (%)")
    ax.set_ylim(0, 75)
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    despine(ax)
    save(fig, out, "fig_robustness")


# --------------------------------------------------------------------------- #

def tables(res, derived, out):
    L = []
    cfg = res["config"]
    A = L.append

    A(r"% Baseline comparison under one protocol.")
    A(r"\begin{table}[t]")
    A(r"\caption{Brand identification under one protocol: identical split, "
      r"reference list and machine. %d reference brands, %d pooled queries over "
      r"%d seeds. Intervals are bootstrap 95\%% CIs; $\Delta$ is a paired "
      r"permutation test against the proposed system.}"
      % (cfg["reference_list_size"], cfg["n_queries_pooled"], len(cfg["seeds"])))
    A(r"\label{tab:baselines}")
    A(r"\centering")
    A(r"\begin{tabular}{lrrrrrr}")
    A(r"\hline")
    A(r"Method & Top-1 & 95\% CI & Top-3 & Top-5 & MRR & $\Delta$ \\")
    A(r"\hline")
    for m in res["methods"]:
        vp = m.get("vs_proposed")
        dl = (f"${-vp['mean_difference']*100:+.1f}$"
              + ("$^{*}$" if vp["p_value"] < 0.05 else "")) if vp else "---"
        nm = r"\textbf{Proposed}" if m["name"] == "Proposed" else m["name"]
        A(f"{nm} & {m['top1']*100:.1f} & "
          f"[{m['top1_ci95'][0]*100:.1f}, {m['top1_ci95'][1]*100:.1f}] & "
          f"{m['top3']*100:.1f} & {m['top5']*100:.1f} & {m['mrr']:.3f} & {dl} \\\\")
    A(r"\hline")
    A(r"\multicolumn{7}{l}{\footnotesize $^{*}p<0.05$. "
      r"Chance top-1 $=%.1f\%%$.} \\" % (res["chance_top1"] * 100))
    A(r"\end{tabular}")
    A(r"\end{table}")
    A("")

    A(r"% Branch ablation.")
    A(r"\begin{table}[t]")
    A(r"\caption{Branch ablation. Every configuration is scored on the "
      r"identical evaluation half, so each $\Delta$ is paired and tested by "
      r"permutation over per-query outcomes.}")
    A(r"\label{tab:ablation}")
    A(r"\centering")
    A(r"\begin{tabular}{lrrrrr}")
    A(r"\hline")
    A(r"Configuration & Top-1 & Top-3 & Top-5 & MRR & $\Delta$ vs M0 \\")
    A(r"\hline")
    for a in res["ablation"]:
        if a["p_value"] is None:
            dl = "---"
        else:
            dl = (f"${a['delta_vs_m0']*100:+.1f}$"
                  + ("$^{*}$" if a["p_value"] < 0.05 else
                     f"\\,(p={a['p_value']:.2f})"))
        A(f"{a['name']} & {a['top1']*100:.1f} & {a['top3']*100:.1f} & "
          f"{a['top5']*100:.1f} & {a['mrr']:.3f} & {dl} \\\\")
    A(r"\hline")
    A(r"\end{tabular}")
    A(r"\end{table}")
    A("")

    if derived.exists():
        d = json.loads(derived.read_text())["results"]
        A(r"% Robustness and open set.")
        A(r"\begin{table}[t]")
        A(r"\caption{Derived evaluation sets. The manipulated set applies the "
          r"evasion families of~\cite{ji2025evaluating} to the query side only; "
          r"the open-set row queries brands withheld from the reference list.}")
        A(r"\label{tab:derived}")
        A(r"\centering")
        A(r"\begin{tabular}{llr}")
        A(r"\hline")
        A(r"Set & Condition & Top-1 / AUROC \\")
        A(r"\hline")
        m = d["manipulated"]
        A(r"\multirow{5}{*}{Manipulated} & clean & %.1f \\" % (m["clean"] * 100))
        for k, lab in [("logo_removal", "logo removal"),
                       ("colour_shift", "colour shift"),
                       ("rescale", "rescale"),
                       ("logo_perturb", r"logo perturb ($\epsilon$=16)")]:
            A(r" & %s & %.1f ($%+.1f$) \\" %
              (lab, m[k] * 100, (m[k] - m["clean"]) * 100))
        h = d["held_out"]
        A(r"\hline")
        A(r"\multirow{2}{*}{Held-out brands} & fitted brands & %.1f \\"
          % (h["fitted_brands_top1"] * 100))
        A(r" & held-out brands & %.1f \\" % (h["held_out_top1"] * 100))
        if "openset" in res:
            o = res["openset"]
            A(r"\hline")
            A(r"Open set & %d unseen-brand queries & %.3f AUROC \\"
              % (o["n_unknown"], o["auroc"]))
            A(r" & rejection rate & %.1f\%% \\"
              % (o["unknown_rejection_rate"] * 100))
        A(r"\hline")
        A(r"\end{tabular}")
        A(r"\end{table}")

    p = out / "tables.tex"
    p.write_text("\n".join(L), encoding="utf-8")
    print(f"  tables.tex")


def main():
    src = ROOT / "artifacts" / "paper" / "paper_results.json"
    if not src.is_file():
        sys.exit(f"missing {src}; run scripts/make_ablation_report.py first")
    res = json.loads(src.read_text())
    derived = ROOT / "artifacts" / "derived" / "derived_results.json"
    out = ROOT / "artifacts" / "paper" / "figures"

    print("writing figures ...")
    fig_baselines(res, out)
    fig_cmc(res, out)
    fig_accuracy_runtime(res, out)
    fig_ablation(res, out)
    fig_openset(res, out)
    fig_robustness(out, derived)
    tables(res, derived, out)
    print(f"\nall assets in {out}")


if __name__ == "__main__":
    main()
