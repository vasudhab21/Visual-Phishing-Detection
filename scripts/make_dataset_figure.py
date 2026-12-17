#!/usr/bin/env python3
"""
Figure: example pages from the Phishpedia corpus, with the logo annotation
Stage 2 reads drawn on top.

    python scripts/make_dataset_figure.py

Writes artifacts/paper/figures/fig_dataset_examples.{pdf,png}. Four samples
from different brands and sectors; the box is the highest-confidence entry in
each sample's yolo_coords.txt, which is the corpus's own annotation, not a
prediction of ours.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CORPUS = Path("/Users/harsh/Downloads/phishpedia")
OUT = ROOT / "artifacts" / "paper" / "figures"

SURFACE = "#fcfcfb"
INK = "#1a1a1a"
BOX = "#8a3324"

# One per sector, so the figure shows the range of page designs in the corpus.
SAMPLES = [
    "PayPal Inc.+2019-07-28-14`50`12",
    "Netflix Inc.+2019-07-28-20`55`21",
    "Bank of America+2019-07-28-23`25`55",
    "DHL Airways, Inc.+2019-07-28-17`55`04",
]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "savefig.bbox": "tight",
    "savefig.dpi": 400,
})


def best_box(d: Path):
    """Highest-confidence logo box from the corpus annotation, if present."""
    f = d / "yolo_coords.txt"
    if not f.is_file():
        return None
    best, bc = None, -1.0
    for line in f.read_text().splitlines():
        if "\t" not in line:
            continue
        coords, conf = line.rsplit("\t", 1)
        try:
            xy = ast.literal_eval(coords.strip())
            c = float(conf)
        except (ValueError, SyntaxError):
            continue
        if c > bc:
            best, bc = xy, c
    return best


def info_field(d: Path, key: str) -> str:
    f = d / "info.txt"
    if not f.is_file():
        return ""
    try:
        return str(ast.literal_eval(f.read_text()).get(key, ""))
    except (ValueError, SyntaxError):
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=str(CORPUS))
    ap.add_argument("--aspect", type=float, default=16/9,
                    help="width:height of the viewport cropped from each page")
    args = ap.parse_args()
    corpus = Path(args.corpus)

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.05))
    for ax, name in zip(axes.ravel(), SAMPLES):
        d = corpus / name
        shot = d / "shot.png"
        if not shot.is_file():
            ax.axis("off")
            ax.text(0.5, 0.5, "missing", ha="center", va="center")
            continue

        im = Image.open(shot).convert("RGB")
        w, h = im.size
        # Uniform viewport from the top of every page, so the panels share one
        # aspect ratio however long the original capture was.
        keep = min(h, int(round(w / args.aspect)))
        ax.imshow(im.crop((0, 0, w, keep)))

        b = best_box(d)
        if b:
            x0, y0, x1, y1 = b
            if y0 < keep:
                ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0,
                                       fill=False, edgecolor=BOX, lw=1.3))

        brand = info_field(d, "brand") or name.split("+")[0]
        sector = info_field(d, "sector")
        ax.set_title(brand, fontsize=7, color=INK, pad=3)
        ax.set_xlabel(sector, fontsize=6, color="#6b6b6b", labelpad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#c8c8c4")
            s.set_linewidth(0.6)

    fig.subplots_adjust(hspace=0.38, wspace=0.06)

    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_dataset_examples.{ext}")
    plt.close(fig)
    print(f"wrote {OUT/'fig_dataset_examples.pdf'} / .png")


if __name__ == "__main__":
    main()
