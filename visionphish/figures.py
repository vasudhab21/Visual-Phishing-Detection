"""
Publication figures for the paper, drawn from a results JSON.

Conventions, and why
--------------------
These are IEEE two-column figures, so they are built for a 3.5in column, 8pt
type, and vector (PDF) output. Two constraints follow from print that do not
apply to a screen chart:

  * **Colour is never the only encoding.** Papers get printed and photocopied in
    greyscale, and roughly 8% of male readers have a colour vision deficiency.
    Every series therefore carries a distinct marker and line style as well as a
    hue, so the figure survives both.
  * **Hues are assigned in fixed order, per method, and never cycled.** A method
    keeps its colour across every figure in the paper, so a reader who learns
    "orange is HOG" in Fig. 2 can rely on it in Fig. 5. Dropping a method from
    one figure must not repaint the others.

The palette is Okabe-Ito, ordered so that adjacent pairs clear a deuteranopia
separation of dE 9.6 (OKLab x100). The worst non-adjacent pair sits at 7.6,
inside the 6-8 band that is permissible only with secondary encoding -- which
the markers and line styles supply.

Every function takes a results dict and returns a matplotlib Figure, so they can
be composed, re-styled or saved in whatever format is wanted. `save_all` writes
the standard set.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt    # noqa: E402
import numpy as np                 # noqa: E402

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #

COL_WIDTH = 3.5          # IEEE single column, inches
TWO_COL_WIDTH = 7.16     # full page width

# Fixed assignment: a method keeps its hue, marker and dash across all figures.
STYLE = {
    "EMD":       {"c": "#0072B2", "m": "o", "ls": "-"},
    "HOG":       {"c": "#D55E00", "m": "s", "ls": "--"},
    "ORB":       {"c": "#009E73", "m": "^", "ls": "-."},
    "SIFT":      {"c": "#E69F00", "m": "D", "ls": ":"},
    "VGG16":     {"c": "#CC79A7", "m": "v", "ls": (0, (3, 1, 1, 1))},
    "ResNet50":  {"c": "#56B4E9", "m": "P", "ls": (0, (5, 2))},
    "Triplet":   {"c": "#8C564B", "m": "X", "ls": (0, (1, 1))},
    "Proposed":  {"c": "#000000", "m": "*", "ls": "-"},
}
FALLBACK = {"c": "#666666", "m": ".", "ls": "-"}

# Ablation configurations are a sequential story, not independent entities, so
# they get a single-hue ramp rather than categorical colours.
ABLATION_RAMP = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c"]


def style_of(name: str) -> dict:
    """Hue/marker/dash for a method. Unknown names get a neutral grey."""
    if name in STYLE:
        return STYLE[name]
    for key in STYLE:
        if key.lower() in name.lower():
            return STYLE[key]
    return FALLBACK


def use_paper_style() -> None:
    """Typographic settings matched to an IEEE conference template."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "grid.linewidth": 0.4,
        "lines.linewidth": 1.3,
        "lines.markersize": 4,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.color": "#999999",
        "axes.axisbelow": True,          # grid behind the data
        "axes.spines.top": False,        # recessive frame
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 400,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "legend.frameon": False,
    })


# --------------------------------------------------------------------------- #
# Fig. 1 — baseline comparison
# --------------------------------------------------------------------------- #

def fig_baseline_comparison(results: dict, metric: str = "top1",
                            also: str = "top5") -> plt.Figure:
    """
    Grouped bars: every method's top-1 and top-5, with 95% bootstrap intervals.

    This is the figure that answers "does the proposed system beat the
    baselines", so the intervals are not decoration. At roughly 150 queries the
    standard error is about 4 points, and two bars whose intervals overlap
    heavily are not separated by the data no matter how different the heights
    look.
    """
    use_paper_style()
    methods = results.get("methods", [])
    if not methods:
        raise ValueError("results['methods'] is empty")

    names = [m["name"] for m in methods]
    v1 = np.array([m.get(metric, np.nan) for m in methods]) * 100
    v2 = np.array([m.get(also, np.nan) for m in methods]) * 100

    def errs(key):
        lo, hi = [], []
        for m in methods:
            ci = m.get(f"{key}_ci95")
            val = m.get(key, np.nan) * 100
            if ci and np.isfinite(ci[0]):
                lo.append(max(0.0, val - ci[0] * 100))
                hi.append(max(0.0, ci[1] * 100 - val))
            else:
                lo.append(0.0); hi.append(0.0)
        return np.vstack([lo, hi])

    x = np.arange(len(names))
    w = 0.38
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.5))

    cols = [style_of(n)["c"] for n in names]
    # 2px surface gap between adjacent fills: drawn as a light edge.
    ax.bar(x - w / 2, v1, w, yerr=errs(metric), capsize=2,
           color=cols, edgecolor="white", linewidth=0.6,
           error_kw={"elinewidth": 0.7, "ecolor": "#444444"}, label="top-1")
    ax.bar(x + w / 2, v2, w, yerr=errs(also), capsize=2,
           color=cols, alpha=0.45, edgecolor="white", linewidth=0.6,
           error_kw={"elinewidth": 0.7, "ecolor": "#444444"}, label="top-5")

    chance = results.get("chance_top1")
    if chance:
        ax.axhline(chance * 100, color="#444444", ls=":", lw=0.8)
        # Anchored at the left edge and below the line, where no bar reaches.
        ax.annotate(f"chance {chance*100:.1f}%", (-0.45, chance * 100),
                    xytext=(0, -7), textcoords="offset points",
                    ha="left", va="top", fontsize=6, color="#444444")

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("brand identification (%)")
    ax.set_ylim(0, max(np.nanmax(v2 + errs(also)[1]) * 1.22, 10))

    # Direct-label the solid bars, clear of the error bar rather than on it.
    # Values stay in ink; the bar beside them carries the identity.
    top_err = errs(metric)[1]
    for xi, val, e in zip(x - w / 2, v1, top_err):
        if np.isfinite(val):
            ax.annotate(f"{val:.0f}", (xi, val + e), xytext=(0, 3),
                        textcoords="offset points", ha="center",
                        fontsize=6, color="#222222")

    # Solid/translucent already distinguishes the two groups; the legend names
    # them. Grey patches keep identity out of the legend's colour.
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="#555555", label="top-1"),
                       Patch(facecolor="#555555", alpha=0.45, label="top-5")],
              loc="upper left", ncol=2)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Fig. 2 — ROC overlay
# --------------------------------------------------------------------------- #

def fig_roc(results: dict, key: str = "roc", title: str = "") -> plt.Figure:
    """
    ROC curves for the detection task, one per method, log-x.

    Log x because the operating point that matters is at a low false-positive
    rate: a detector scanning live traffic is budgeted by how many legitimate
    pages it may flag. On a linear axis the entire useful region is compressed
    against the origin.

    Only drawn when true negatives exist -- `run_benchmark` omits the `roc` key
    entirely when no legitimate pages were supplied, and this raises rather than
    drawing a curve that would misrepresent wrong-brand phishing as benign.
    """
    use_paper_style()
    curves = results.get(key)
    if not curves:
        raise ValueError(
            "no ROC data in results: detection needs legitimate pages as true "
            "negatives. Capture a benign set first "
            "(scripts/capture_references.py --no-login).")

    fig, ax = plt.subplots(figsize=(COL_WIDTH, 3.0))
    for c in curves:
        st = style_of(c["name"])
        fpr = np.asarray(c["fpr"], dtype=float)
        tpr = np.asarray(c["tpr"], dtype=float)
        lab = f"{c['name']} {c.get('auc', float('nan')):.3f}"
        ax.plot(np.maximum(fpr, 1e-4), tpr, color=st["c"], ls=st["ls"],
                marker=st["m"], markevery=max(len(fpr) // 5, 1),
                markersize=3, label=lab)

    ax.plot([1e-4, 1], [1e-4, 1], color="#999999", lw=0.7, ls=":", zorder=0)
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    if title:
        ax.set_title(title)

    # Below the axes, not over the curves. At six series a legend placed inside
    # covers the low-FPR region, which is the only part of an ROC worth reading.
    ncol = 2 if len(curves) > 4 else 1
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=ncol,
              title="method and AUC", title_fontsize=7, handlelength=2.6,
              columnspacing=1.1, borderaxespad=0.0)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Fig. 3 — ablation
# --------------------------------------------------------------------------- #

def fig_ablation(results: dict) -> plt.Figure:
    """
    Per-configuration accuracy and the paired delta against M0.

    Two panels because they answer different questions and share no scale --
    which is also why this is not a dual-axis chart. The left panel is absolute
    accuracy; the right is the paired per-seed difference from M0, which is the
    quantity the ablation is actually about. Pairing cancels split difficulty,
    the dominant variance term on this data.
    """
    use_paper_style()
    abl = results.get("ablation", [])
    if not abl:
        raise ValueError("results['ablation'] is empty")

    names = [a["name"] for a in abl]
    acc = np.array([a.get("top1", np.nan) for a in abl]) * 100
    delta = np.array([a.get("delta_vs_m0", 0.0) for a in abl]) * 100
    pvals = [a.get("p_value") for a in abl]

    lo = np.array([max(0.0, acc[i] - (abl[i].get("top1_ci95") or [np.nan, np.nan])[0] * 100)
                   if abl[i].get("top1_ci95") else 0.0 for i in range(len(abl))])
    hi = np.array([max(0.0, (abl[i].get("top1_ci95") or [np.nan, np.nan])[1] * 100 - acc[i])
                   if abl[i].get("top1_ci95") else 0.0 for i in range(len(abl))])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(TWO_COL_WIDTH, 2.4))
    x = np.arange(len(names))
    ramp = [ABLATION_RAMP[min(i, len(ABLATION_RAMP) - 1)] for i in range(len(names))]

    ax1.bar(x, acc, 0.62, yerr=np.vstack([lo, hi]), capsize=2, color=ramp,
            edgecolor="white", linewidth=0.6,
            error_kw={"elinewidth": 0.7, "ecolor": "#444444"})
    ax1.set_xticks(x); ax1.set_xticklabels(names, rotation=20, ha="right")
    ax1.set_ylabel("top-1 (%)")
    ax1.set_title("(a) absolute accuracy")
    ax1.set_ylim(0, np.nanmax(acc + hi) * 1.18)
    # Clear of the whisker, not on it.
    for xi, v, e in zip(x, acc, hi):
        if np.isfinite(v):
            ax1.annotate(f"{v:.1f}", (xi, v + e), xytext=(0, 3),
                         textcoords="offset points", ha="center",
                         fontsize=6, color="#222222")

    # Signed deltas: a diverging encoding, so two hues around a neutral zero.
    cols = ["#2166ac" if d >= 0 else "#b2182b" for d in delta]
    ax2.bar(x, delta, 0.62, color=cols, edgecolor="white", linewidth=0.6)
    ax2.axhline(0, color="#444444", lw=0.7)
    ax2.set_xticks(x); ax2.set_xticklabels(names, rotation=20, ha="right")
    ax2.set_ylabel(r"$\Delta$ top-1 vs M0 (pp)")
    ax2.set_title("(b) paired difference from M0")

    # Headroom both ways so the signed labels and the footnote have somewhere
    # to sit that is not on top of a bar.
    span = np.nanmax(np.abs(delta)) if np.isfinite(delta).any() else 1.0
    ax2.set_ylim(min(delta.min(), 0) - span * 0.38,
                 max(delta.max(), 0) + span * 0.22)

    # Significance marked explicitly rather than left to the reader's eye.
    for xi, d, p in zip(x, delta, pvals):
        if p is None:
            continue
        mark = "*" if p < 0.05 else ""
        ax2.annotate(f"{d:+.1f}{mark}", (xi, d),
                     xytext=(0, 3 if d >= 0 else -8),
                     textcoords="offset points", ha="center",
                     va="bottom" if d >= 0 else "top",
                     fontsize=6, color="#222222")
    ax2.annotate("* p < 0.05, paired permutation test",
                 (0.02, 0.03), xycoords="axes fraction", ha="left",
                 fontsize=6, color="#555555")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Fig. 4 — sensitivity curves
# --------------------------------------------------------------------------- #

def fig_sensitivity(results: dict, key: str = "refs_sweep",
                    xlabel: str = "reference pages per brand",
                    logx: bool = True) -> plt.Figure:
    """
    Accuracy against a swept parameter, one line per method, shaded intervals.

    Used for two sweeps: references per brand, and reference-list size. The
    second is the one that answers the open-set objection -- if accuracy holds
    as the list grows from 24 to 300 brands, the list can be grown without
    retraining, which is the system's deployment story.
    """
    use_paper_style()
    sweep = results.get(key)
    if not sweep:
        raise ValueError(f"no '{key}' in results")

    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.4))
    for series in sweep:
        st = style_of(series["name"])
        xs = np.asarray(series["x"], dtype=float)
        ys = np.asarray(series["top1"], dtype=float) * 100
        ax.plot(xs, ys, color=st["c"], ls=st["ls"], marker=st["m"],
                label=series["name"])
        ci = series.get("ci95")
        if ci:
            ci = np.asarray(ci, dtype=float) * 100
            ax.fill_between(xs, ci[:, 0], ci[:, 1], color=st["c"], alpha=0.13,
                            linewidth=0)

    if logx:
        ax.set_xscale("log", base=2)
        ax.set_xticks(sweep[0]["x"])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(xlabel)
    ax.set_ylabel("top-1 (%)")

    # Past four series an inside legend lands on the data whatever loc='best'
    # decides, because the lines span the panel. Below the axes is predictable.
    if len(sweep) > 4:
        fig.set_size_inches(COL_WIDTH, 2.9)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  ncol=3, columnspacing=1.0, handlelength=2.4,
                  borderaxespad=0.0)
    else:
        ax.legend(loc="best")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Fig. 5 — accuracy against cost
# --------------------------------------------------------------------------- #

def fig_accuracy_runtime(results: dict) -> plt.Figure:
    """
    Accuracy against seconds per page, log-x.

    Table II of the paper reports a 80x spread in per-page time across methods,
    which makes accuracy alone a misleading ranking: a method that is two points
    better and fifteen seconds slower is not better for a scanner. Plotting both
    puts the trade-off in one place.
    """
    use_paper_style()
    methods = [m for m in results.get("methods", [])
               if np.isfinite(m.get("seconds_per_page", np.nan))]
    if not methods:
        raise ValueError("no timing data in results['methods']")

    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.4))
    for m in methods:
        st = style_of(m["name"])
        ax.scatter(m["seconds_per_page"], m["top1"] * 100, s=46,
                   color=st["c"], marker=st["m"], edgecolor="white",
                   linewidth=0.7, zorder=3)
        ax.annotate(m["name"], (m["seconds_per_page"], m["top1"] * 100),
                    xytext=(4, 3), textcoords="offset points",
                    fontsize=6.5, color="#222222")
    ax.set_xscale("log")
    ax.set_xlabel("seconds per page")
    ax.set_ylabel("top-1 (%)")

    # Direct labels sit to the right of each point, so the right margin has to
    # hold a word. On a log axis that is a multiplicative, not additive, pad.
    xs = np.array([m["seconds_per_page"] for m in methods], dtype=float)
    ys = np.array([m["top1"] for m in methods], dtype=float) * 100
    ax.set_xlim(xs.min() * 0.55, xs.max() * 4.0)
    ax.set_ylim(ys.min() - 6, ys.max() + 7)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Fig. 6 — robustness
# --------------------------------------------------------------------------- #

def fig_manipulation(results: dict) -> plt.Figure:
    """
    Accuracy under the evasion families of ref [20], grouped by method.

    The clean condition is the reference bar in each group; everything else is
    the cost of that manipulation. Logo removal is the family that matters --
    it is what attackers actually do, and a logo-centric detector has no answer
    to it.
    """
    use_paper_style()
    man = results.get("manipulation")
    if not man:
        raise ValueError("no 'manipulation' in results")

    conditions = man["conditions"]
    methods = man["methods"]
    x = np.arange(len(conditions))
    n = len(methods)
    w = 0.8 / n

    fig, ax = plt.subplots(figsize=(TWO_COL_WIDTH, 2.4))
    for i, m in enumerate(methods):
        st = style_of(m["name"])
        vals = np.asarray(m["top1"], dtype=float) * 100
        ax.bar(x + (i - (n - 1) / 2) * w, vals, w * 0.92, color=st["c"],
               edgecolor="white", linewidth=0.5, label=m["name"])

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ") for c in conditions])
    ax.set_ylabel("top-1 (%)")

    # Above the panel: an inside legend lands on whichever group happens to be
    # tallest, and which group that is depends on the data.
    hi = max(max(np.asarray(m["top1"], dtype=float)) for m in methods) * 100
    ax.set_ylim(0, hi * 1.16)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01),
              ncol=min(n, 4), borderaxespad=0.0, columnspacing=1.2)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #

def save_all(results: dict, outdir: str | Path = "artifacts/figures",
             fmts: tuple = ("pdf", "png")) -> list:
    """
    Write every figure the results support; skip the ones they do not.

    Missing data is reported rather than fabricated -- a figure that cannot be
    drawn means the experiment behind it has not been run.
    """
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("fig_baselines", fig_baseline_comparison, {}),
        ("fig_roc", fig_roc, {}),
        ("fig_ablation", fig_ablation, {}),
        ("fig_refs_sweep", fig_sensitivity,
         {"key": "refs_sweep", "xlabel": "reference pages per brand"}),
        ("fig_brandlist", fig_sensitivity,
         {"key": "brandlist_sweep", "xlabel": "reference list size (brands)"}),
        ("fig_accuracy_runtime", fig_accuracy_runtime, {}),
        ("fig_manipulation", fig_manipulation, {}),
    ]
    written = []
    for stem, fn, kw in jobs:
        try:
            fig = fn(results, **kw)
        except Exception as exc:
            print(f"  skip {stem}: {exc}")
            continue
        for ext in fmts:
            p = out / f"{stem}.{ext}"
            fig.savefig(p)
            written.append(str(p))
        plt.close(fig)
        print(f"  wrote {stem}")
    return written
