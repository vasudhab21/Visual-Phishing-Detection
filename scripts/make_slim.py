#!/usr/bin/env python3
"""
Shrink the Phishpedia corpus to the pages that actually carry information.

    python scripts/make_slim.py                                   # manifest only (instant)
    python scripts/make_slim.py --copy data/phishpedia_slim       # + a compact copy of the files

Why this loses nothing
  25,453 labelled pages collapse to ~4,200 distinct renderings (pHash duplicate groups from
  rp_clean.py). phish_detect.py / brand_id_bench.py / rp_fast.py already score ONE page per group
  (the first by path), so the other ~21k pages are never looked at. Keeping that one page per
  group - the same one the scripts pick - gives identical splits and reuses every cached
  embedding, while cutting the corpus ~6x in pages and ~20 GB -> ~2-3 GB on disk.

Options
  --per-group N    keep up to N members per group (rp_run.py can use up to 5 for training variety)
  --min-groups N   drop brands with fewer distinct groups (they can never be split anyway)
  --max-groups N   cap groups per brand (PayPal has 291; the scripts use at most ref+q = 32)
  --copy DIR       copy only the files the pipeline reads into DIR and point the manifest there
"""

import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path

KEEP_FILES = ("shot.png", "html.txt", "info.txt", "yolo_coords.txt", "coords.txt", "coordinates.txt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/phishpedia_clean/manifest_mac.csv")
    ap.add_argument("--out", default="data/phishpedia_clean/manifest_slim.csv")
    ap.add_argument("--per-group", type=int, default=1)
    ap.add_argument("--min-groups", type=int, default=1)
    ap.add_argument("--max-groups", type=int, default=0, help="0 = no cap")
    ap.add_argument("--copy", default="", help="folder to copy the kept samples into")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.manifest, newline="", encoding="utf-8")))
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["brand"]][r["group"] or r["id"]].append(r)

    kept = []
    for b in sorted(groups):
        gs = groups[b]
        if len(gs) < a.min_groups:
            continue
        keys = sorted(gs, key=lambda g: min(m["path"] for m in gs[g]))
        if a.max_groups:
            keys = keys[: a.max_groups]
        for g in keys:
            kept += sorted(gs[g], key=lambda r: r["path"])[: a.per_group]

    src_bytes = dst_bytes = 0
    if a.copy:
        dst_root = Path(a.copy)
        for i, r in enumerate(kept):
            src = Path(r["path"]).parent
            dst = dst_root / src.name
            dst.mkdir(parents=True, exist_ok=True)
            for f in KEEP_FILES:
                s = src / f
                if s.is_file():
                    src_bytes += s.stat().st_size
                    if not (dst / f).is_file():
                        shutil.copy2(s, dst / f)
                    dst_bytes += (dst / f).stat().st_size
            r["path"] = str((dst / "shot.png").resolve())
            if (i + 1) % 500 == 0:
                print(f"  copied {i + 1}/{len(kept)}", flush=True)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(kept)

    nb = len({r["brand"] for r in kept})
    print(f"{len(rows)} pages / {len({r['brand'] for r in rows})} brands  ->  "
          f"{len(kept)} pages / {nb} brands  ({len(kept) / len(rows):.0%})")
    if a.copy:
        print(f"copied {dst_bytes / 1e9:.2f} GB into {a.copy}")
    print(f"manifest: {a.out}")


if __name__ == "__main__":
    main()
