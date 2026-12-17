#!/usr/bin/env python3
"""
Check that the logo boxes in yolo_coords.txt are read correctly BEFORE a long run.

    python scripts/rp_check_logos.py --manifest data/phishpedia_clean/manifest.csv

Prints the raw text of three coordinate files and saves logo_check.png: 8 screenshots with the
boxes the code will use drawn in green. If the green boxes do not sit on the logos, send the
printed text so the parser can be adjusted (or try --logo-class 1).
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regionphish.regions import read_page  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/phishpedia_clean/manifest.csv")
    ap.add_argument("--logo-class", type=int, default=0)
    ap.add_argument("--out", default="logo_check.png")
    a = ap.parse_args()

    with open(a.manifest, newline="", encoding="utf-8") as fh:
        paths = [r["path"] for r in csv.DictReader(fh)]
    random.Random(1).shuffle(paths)

    shown, tiles, with_box, tried = 0, [], 0, 0
    for p in paths[:400]:
        d = Path(p).parent
        f = next((d / n for n in ("yolo_coords.txt", "coords.txt") if (d / n).is_file()), None)
        tried += 1
        if f is None:
            continue
        if shown < 3:
            print(f"--- {f}\n{f.read_text(encoding='utf-8', errors='replace')[:300]}")
            shown += 1
        rgb, boxes = read_page(p, boxes=True, logo_class=a.logo_class)
        if rgb is None:
            continue
        with_box += bool(boxes)
        if len(tiles) < 8:
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
            for x1, y1, x2, y2 in boxes or []:
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 4)
            if not boxes:
                cv2.putText(img, "no box", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
            tiles.append(cv2.resize(img, (480, 360)))
    if not tiles:
        sys.exit("no coordinate files found next to the screenshots")
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
    cv2.imencode(".png", grid)[1].tofile(a.out)
    print(f"\npages with a usable logo box: {with_box} of {tried} checked")
    print(f"saved {a.out} - open it and check the green boxes sit on the logos")


if __name__ == "__main__":
    main()