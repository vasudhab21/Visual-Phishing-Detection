#!/usr/bin/env python3
"""
Clean a Phishpedia-style folder before training.

    python scripts/rp_clean.py --root "D:/phishpedia" --out data/phishpedia_clean

What it does
  1. Quality check. A page is set aside only when its screenshot is genuinely unusable:
       unreadable  - the file cannot be decoded as an image
       blank       - the screenshot is (almost) one flat colour, e.g. a white or error page
       tiny        - narrower than 300 px or shorter than 200 px
       conflict    - byte-identical screenshot filed under two different brands
     These pages carry no brand evidence, so removing them does not cost the model anything.
  2. Duplicate grouping. Pages of the same brand are grouped when their files are
     byte-identical (MD5) or their 64-bit perceptual hashes differ by <= --thresh bits.
     NO page is deleted. Every page keeps its row and gets a `group` id and `group_size`.
     The runner then
       * never puts two members of one group on different sides of a split (no leakage),
       * trains on every member of a training group, weighted 1/size (no group dominates),
       * scores one page per group at test time (honest accuracy).
     So the dataset keeps its full size and the duplicates stop inflating the results.

Writes into --out:
  manifest.csv          usable pages + group, group_size        (feed this to rp_run.py)
  flagged.csv           pages set aside, with the reason
  brand_counts.csv      pages and distinct groups per brand
  cleaning_report.md    summary, threshold sweep, how many brands each split size supports
  duplicate_examples.png  a few duplicate groups side by side, to check by eye
"""

import argparse
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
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

from regionphish.data import load_manifest, load_phishpedia_folder  # noqa: E402


def inspect(path):
    """-> (md5, phash bits or None, (w, h), grey std, problem or '')."""
    try:
        raw = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None, None, (0, 0), 0.0, "unreadable"
    if raw.size == 0:
        return None, None, (0, 0), 0.0, "unreadable"
    md5 = hashlib.md5(raw.tobytes()).hexdigest()
    g = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if g is None:
        try:
            from PIL import Image, ImageFile
            ImageFile.LOAD_TRUNCATED_IMAGES = True
            g = np.asarray(Image.open(path).convert("L"))
        except Exception:
            return md5, None, (0, 0), 0.0, "unreadable"
    h, w = g.shape[:2]
    small = cv2.resize(g, (256, max(1, int(256 * h / w))), interpolation=cv2.INTER_AREA)
    std = float(small.std())
    s32 = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(s32)[:8, :8]
    bits = (d > np.median(d[1:, 1:])).flatten()
    prob = ""
    if w < 300 or h < 200:
        prob = "tiny"
    elif std < 4.0:
        prob = "blank"
    return md5, bits, (w, h), std, prob


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


POP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)


def group_brand(idx, md5s, bits, thresh):
    """idx: positions of one brand's pages -> {position: root position}."""
    uf = UF(len(idx))
    seen = {}
    for k, i in enumerate(idx):
        if md5s[i] in seen:
            uf.union(k, seen[md5s[i]])
        else:
            seen[md5s[i]] = k
    if thresh >= 0 and len(idx) > 1:
        H = np.packbits(np.stack([bits[i] for i in idx]), axis=1)
        for k in range(len(idx) - 1):
            dist = POP[np.bitwise_xor(H[k], H[k + 1:])].sum(1)
            for off in np.where(dist <= thresh)[0]:
                uf.union(k, k + 1 + off)
    return {i: idx[uf.find(k)] for k, i in enumerate(idx)}


def montage(groups_list, recs, path, per=4, rows=5):
    tiles = []
    for members in groups_list[:rows]:
        row = []
        for i in members[:per]:
            raw = np.fromfile(recs[i].path, dtype=np.uint8)
            im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            im = cv2.resize(im, (320, 180)) if im is not None else np.zeros((180, 320, 3), np.uint8)
            row.append(cv2.copyMakeBorder(im, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
        while len(row) < per:
            row.append(np.full((188, 328, 3), 255, np.uint8))
        label = np.full((28, 328 * per, 3), 255, np.uint8)
        cv2.putText(label, f"{recs[members[0]].brand}  (group of {len(members)})", (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
        tiles += [label, np.hstack(row)]
    if tiles:
        cv2.imencode(".png", np.vstack(tiles))[1].tofile(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="Phishpedia-style folder (Brand+date/shot.png)")
    ap.add_argument("--manifest", help="or an existing manifest.csv instead of --root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--thresh", type=int, default=4,
                    help="pHash bits that may differ inside a duplicate group (0 = only near-identical)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if not (a.root or a.manifest):
        sys.exit("give --root or --manifest")

    recs = load_manifest(a.manifest, a.root) if a.manifest else load_phishpedia_folder(a.root)
    if not recs:
        sys.exit(f"no pages found under {a.root or a.manifest}. Expected <root>/<Brand>+<date>/shot.png")
    print(f"pages found: {len(recs)}  brands: {len({r.brand for r in recs})}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print("reading screenshots (this takes a few minutes for a few thousand pages) ...")
    with ThreadPoolExecutor(a.workers) as ex:
        info = list(ex.map(lambda r: inspect(r.path), recs))
    md5s = [x[0] for x in info]
    bits = [x[1] for x in info]
    prob = [x[4] for x in info]

    # byte-identical screenshot filed under different brands -> the label cannot be trusted
    brands_of = defaultdict(set)
    for r, m in zip(recs, md5s):
        if m:
            brands_of[m].add(r.brand)
    for i, (r, m) in enumerate(zip(recs, md5s)):
        if not prob[i] and m and len(brands_of[m]) > 1:
            prob[i] = "conflict"

    good = [i for i in range(len(recs)) if not prob[i]]
    by_brand = defaultdict(list)
    for i in good:
        by_brand[recs[i].brand].append(i)

    # threshold sweep, for the report
    sweep = {}
    for t in sorted({-1, 0, 2, 4, 6, 8, a.thresh}):
        n = 0
        for b, idx in by_brand.items():
            n += len(set(group_brand(idx, md5s, bits, t).values()))
        sweep[t] = n

    root_of = {}
    for b, idx in by_brand.items():
        root_of.update(group_brand(idx, md5s, bits, a.thresh))
    size = Counter(root_of.values())
    gid = {i: f"{recs[i].brand}|g{root_of[i]}" for i in good}

    # ---- write outputs
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "path", "brand", "label", "url", "host", "group", "group_size"])
        for i in good:
            r = recs[i]
            w.writerow([r.id, r.path, r.brand, r.label, r.url, r.host, gid[i], size[root_of[i]]])
    with open(out / "flagged.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "path", "brand", "reason"])
        for i in range(len(recs)):
            if prob[i]:
                w.writerow([recs[i].id, recs[i].path, recs[i].brand, prob[i]])
    counts = sorted(((b, len(idx), len({root_of[i] for i in idx})) for b, idx in by_brand.items()),
                    key=lambda x: (-x[2], -x[1], x[0]))
    with open(out / "brand_counts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["brand", "pages", "distinct_groups"])
        w.writerows(counts)

    big = sorted({root_of[i] for i in good}, key=lambda g: -size[g])
    members = defaultdict(list)
    for i in good:
        members[root_of[i]].append(i)
    montage([members[g] for g in big if size[g] > 1], recs, out / "duplicate_examples.png")

    reasons = Counter(p for p in prob if p)
    n_groups = len(set(root_of.values()))
    def usable(need):
        return sum(1 for _, _, d in counts if d >= need)

    L = []
    L.append("# Phishpedia cleaning report\n")
    L.append(f"- pages found: **{len(recs)}** across {len({r.brand for r in recs})} brands")
    L.append(f"- set aside as unusable: **{len(recs) - len(good)}** "
             + (f"({', '.join(f'{k} {v}' for k, v in reasons.most_common())})" if reasons else "(none)"))
    L.append(f"- kept: **{len(good)}** pages, all of them used by the runner")
    L.append(f"- duplicate groups at pHash <= {a.thresh}: **{n_groups}** distinct pages "
             f"({100 * (1 - n_groups / max(1, len(good))):.1f}% of kept pages are copies of another page)")
    L.append(f"- largest groups: " + ", ".join(f"{recs[g].brand} x{size[g]}" for g in big[:5]))
    L.append("\n## Threshold sweep (how strict 'duplicate' is)\n")
    L.append("| pHash bits allowed to differ | distinct pages |")
    L.append("|---|---|")
    for t, n in sweep.items():
        L.append(f"| {'exact bytes only' if t < 0 else t} | {n} |")
    L.append("\nA lower threshold keeps more pages apart but lets near-copies leak across splits; "
             "check duplicate_examples.png and raise/lower --thresh if the groups look wrong.\n")
    L.append("## Brands each split size supports (distinct groups needed = ref + queries)\n")
    L.append("| ref | queries (train/cal/test) | groups needed | usable brands |")
    L.append("|---|---|---|---|")
    for ref, qt in [(3, (3, 2, 3)), (4, (4, 2, 4)), (5, (4, 2, 4)), (5, (6, 3, 6)), (8, (8, 6, 8))]:
        need = ref + sum(qt)
        L.append(f"| {ref} | {qt[0]}/{qt[1]}/{qt[2]} | {need} | {usable(need)} |")
    L.append("\n## Top 25 brands\n")
    L.append("| brand | pages | distinct groups |")
    L.append("|---|---|---|")
    for b, n, d in counts[:25]:
        L.append(f"| {b} | {n} | {d} |")
    (out / "cleaning_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    print("\n".join(L[:6]))
    print("\nthreshold sweep (pHash bits allowed to differ -> distinct pages):")
    for t, n in sweep.items():
        print(f"  {'exact bytes only' if t < 0 else t:>16} -> {n}")
    print("\nbrands each split size supports:")
    for line in L[L.index("| ref | queries (train/cal/test) | groups needed | usable brands |") + 2:][:5]:
        print("  " + line)
    print(f"\nwritten to {out}/ : manifest.csv, flagged.csv, brand_counts.csv, cleaning_report.md, duplicate_examples.png")


if __name__ == "__main__":
    main()