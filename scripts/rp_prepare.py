#!/usr/bin/env python3
"""
Audit a dataset BEFORE training: does it have what the region pipeline needs?

  python scripts/rp_prepare.py --source phish360 --root D:/phish360 --out data/phish360_manifest.csv

Prints: how many pages, how many carry a brand label, how many are visual duplicates, and
how many brands have enough DISTINCT pages for the split you intend to run. Writes a
manifest.csv you can open in a spreadsheet and correct (brand names, labels) if the loader
guessed a column wrong.
"""

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

for _s in (sys.stdout, sys.stderr):          # Windows consoles default to cp1252
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regionphish.data import load_manifest, load_phish360, load_phishpedia, save_manifest   # noqa: E402
from regionphish.dedup import group_duplicates                                              # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["manifest", "phishpedia", "phish360"], required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--root")
    ap.add_argument("--index", default="artifacts/index.json")
    ap.add_argument("--out", default="")
    ap.add_argument("--ref", type=int, default=8)
    ap.add_argument("--q-total", type=int, default=22, help="train+cal+test queries per brand")
    ap.add_argument("--dedup-thresh", type=int, default=6)
    a = ap.parse_args()

    recs = (load_manifest(a.manifest, a.root) if a.source == "manifest" else
            load_phishpedia(a.index, a.root) if a.source == "phishpedia" else load_phish360(a.root))
    print(f"records found: {len(recs)}")
    if not recs:
        sys.exit("nothing found — check --root, or write a manifest.csv by hand "
                 "(columns: id,path,brand,label,url,host)")
    ok = [r for r in recs if Path(r.path).is_file()]
    print(f"image file exists: {len(ok)} / {len(recs)}")
    lab = Counter(r.label for r in ok)
    print(f"labels: {dict(lab)}")
    branded = [r for r in ok if r.brand]
    print(f"with a brand label: {len(branded)} / {len(ok)}   ({len({r.brand for r in branded})} brands)")
    print(f"with a URL/host: {sum(1 for r in ok if r.host)} / {len(ok)}")
    if not branded:
        print("\n!! No brand labels. Brand identification cannot be evaluated on this data as loaded.\n"
              "   If the brand is stored elsewhere (a metadata column, the folder name), add it to the\n"
              "   manifest.csv written below and rerun with --source manifest.")
    print("sample records (check these look right):")
    for r in random.Random(1).sample(ok, min(3, len(ok))):
        print(f"   path={r.path}\n   label={r.label!r} brand={r.brand!r} url={r.url[:70]!r}")
    from regionphish.regions import read_rgb
    sample = random.Random(0).sample(ok, min(20, len(ok)))
    sizes, bad = Counter(), []
    for r in sample:
        im = read_rgb(r.path)
        if im is None:
            bad.append(r.path)
        else:
            sizes[f"{im.shape[1]}x{im.shape[0]}"] += 1
    print(f"sample image sizes (first screen): {dict(sizes)}")
    if bad:
        print(f"!! {len(bad)} of {len(sample)} sampled images could not be decoded. First one:")
        p0 = Path(bad[0])
        head = p0.read_bytes()[:12] if p0.exists() else b""
        print(f"   {bad[0]}\n   size on disk: {p0.stat().st_size if p0.exists() else '?'} bytes, first bytes: {head!r}")
        print("   (a real PNG starts with b'\\x89PNG'; 0 bytes or something else means the file is empty or not an image)")
    nb = sum(1 for r in ok if r.label == "phish" and not r.brand)
    print(f"phishing pages with NO brand in the folder name: {nb}")

    if branded:
        g = group_duplicates(branded, a.dedup_thresh)
        ng = len(set(g.values()))
        print(f"\nvisual dedup (pHash <= {a.dedup_thresh}): {len(branded)} pages -> {ng} distinct renderings "
              f"({100*(1-ng/len(branded)):.1f}% duplicates)")
        distinct = defaultdict(lambda: defaultdict(set))
        for r in branded:
            distinct[r.brand][r.label].add(g[r.id])
        rows = []
        for b, d in distinct.items():
            rows.append((b, len(d.get("phish", ())), len(d.get("legit", ()))))
        rows.sort(key=lambda t: -(t[1] + t[2]))
        print(f"\n{'brand':<32}{'distinct phish':>15}{'distinct legit':>16}")
        for b, p, l in rows[:20]:
            print(f"{b[:31]:<32}{p:>15}{l:>16}")
        need_legit = [b for b, p, l in rows if l >= a.ref and p >= a.q_total]
        need_phish = [b for b, p, l in rows if p >= a.ref + a.q_total]
        print(f"\nbrands usable for the split (ref={a.ref}, queries={a.q_total}):")
        print(f"  references from legitimate pages: {len(need_legit)}")
        print(f"  references from phishing pages  : {len(need_phish)}")
        usable = len(set(need_legit) | set(need_phish))
        print(f"  usable in total                 : {usable}")
        print("\nverdict: " + ("OK — enough brands to run rp_run.py." if usable >= 15 else
              "THIN — fewer than 15 usable brands. Lower --brands/--ref/--q-*, add reference pages "
              "(scripts/capture_references.py), or add a second dataset."))
    if a.out:
        save_manifest(recs, a.out)
        print(f"\nmanifest written: {a.out}")


if __name__ == "__main__":
    main()