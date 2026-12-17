"""
Visual deduplication and leakage-safe splitting.

Why this module exists
----------------------
The Phishpedia corpus is not deduplicated at the screenshot level. Measured on it:
150 sampled Outlook pages contain 34 distinct images, with one group of 104 byte
identical copies; Microsoft OneDrive is 77% duplicates, PayPal 61%.

Crucially `family_id` does not catch this — those 150 Outlook pages carry 146
distinct family ids. Kit identity and visual identity are different things here, so
a family-aware split still puts the same picture on both sides of the evaluation.

If a duplicate group straddles the reference and query sets, brand retrieval
degenerates into finding the identical image, every method scores near 1.0, and the
measurement is meaningless. So splits are made over *visual duplicate groups*:
a group is assigned whole to one side or the other, never split.

Grouping is two-level: exact (MD5 of the file) then near-duplicate (perceptual-hash
Hamming distance below a threshold), joined transitively with union-find.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict

import cv2
import numpy as np


def file_md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def image_phash(path) -> np.ndarray | None:
    """64-bit DCT hash of the screenshot, for near-duplicate detection."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    g = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    return (d > np.median(d[1:])).astype(np.uint8)


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def group_duplicates(samples: list, near_thresh: int = 6,
                     progress=None) -> dict:
    """
    Assign every sample a visual-duplicate group id.

    near_thresh is the pHash Hamming distance below which two screenshots count as
    the same picture. 6 of 64 bits is tight enough to keep genuinely different pages
    apart and loose enough to catch re-renders at a different window size.
    """
    md5s, phs = [], []
    for i, s in enumerate(samples):
        try:
            md5s.append(file_md5(s.shot_path))
            phs.append(image_phash(s.shot_path))
        except OSError:
            md5s.append(f"__err{i}")
            phs.append(None)
        if progress and (i + 1) % 500 == 0:
            progress(f"    hashed {i+1}/{len(samples)}")

    uf = _UF(len(samples))

    # Level 1: exact file duplicates.
    by_md5 = defaultdict(list)
    for i, m in enumerate(md5s):
        by_md5[m].append(i)
    for idxs in by_md5.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # Level 2: near-duplicates, within brand only. Comparing across brands would
    # risk merging two brands that happen to share a template, which would silently
    # delete the retrieval task for both.
    by_brand = defaultdict(list)
    for i, s in enumerate(samples):
        if phs[i] is not None:
            by_brand[s.brand].append(i)

    for idxs in by_brand.values():
        H = np.stack([phs[i] for i in idxs])
        # Pairwise Hamming via matrix ops; brand pools are small enough for this.
        D = (H[:, None, :] != H[None, :, :]).sum(axis=2)
        ii, jj = np.where(np.triu(D <= near_thresh, k=1))
        for a, b in zip(ii, jj):
            uf.union(idxs[int(a)], idxs[int(b)])

    return {samples[i].sample_id: uf.find(i) for i in range(len(samples))}


def dedup_stats(samples: list, groups: dict) -> dict:
    per_brand = defaultdict(lambda: [0, set()])
    for s in samples:
        per_brand[s.brand][0] += 1
        per_brand[s.brand][1].add(groups[s.sample_id])
    return {b: {"samples": n, "unique": len(g), "dup_rate": 1 - len(g) / n}
            for b, (n, g) in per_brand.items()}


def visual_split(samples: list, groups: dict, brands: list,
                 n_ref: int, n_query: int, seed: int = 0) -> tuple:
    """
    Per brand, take n_ref + n_query samples from *distinct* visual groups, and put
    no group on both sides.

    One sample per group is kept, so the reference set holds n_ref genuinely
    different renderings of the brand and the query set holds n_query more that the
    reference side has never seen.
    """
    rng = random.Random(seed)
    by_brand = defaultdict(list)
    for s in samples:
        by_brand[s.brand].append(s)

    ref, query, skipped = [], [], []
    for b in brands:
        pool = by_brand.get(b, [])
        seen, reps = set(), []
        order = sorted(pool, key=lambda s: s.sample_id)
        rng.shuffle(order)
        for s in order:
            g = groups[s.sample_id]
            if g in seen:
                continue
            seen.add(g)
            reps.append(s)

        if len(reps) < n_ref + n_query:
            skipped.append((b, f"{len(reps)} unique renderings, need {n_ref+n_query}"))
            continue
        ref.extend(reps[:n_ref])
        query.extend(reps[n_ref:n_ref + n_query])
    return ref, query, skipped
