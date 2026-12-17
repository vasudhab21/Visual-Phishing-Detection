"""
Visual de-duplication. Pages are grouped within a brand by exact bytes (MD5) and by a
64-bit perceptual hash (Hamming distance <= `thresh`, joined transitively; thresh < 0 disables it, leaving exact-copy grouping only). The runner
then uses ONE page per group, so a duplicate can never sit on both sides of a split.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

import cv2
import numpy as np


def _read_gray(path):
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def phash(path):
    g = _read_gray(path)
    if g is None:
        return None
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8]
    return (d > np.median(d[1:, 1:])).flatten()


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def group_duplicates(recs: list, thresh: int = 6) -> dict:
    """record id -> group id (string). Records without a readable image get their own group."""
    by_brand = defaultdict(list)
    for r in recs:
        by_brand[(r.brand, r.label)].append(r)
    groups = {}
    for (brand, label), xs in by_brand.items():
        hashes, md = [], []
        for r in xs:
            try:
                hashes.append(phash(r.path))
                md.append(md5(r.path))
            except OSError:
                hashes.append(None)
                md.append(None)
        uf = _UF(len(xs))
        seen = {}
        for i, m in enumerate(md):
            if m is None:
                continue
            if m in seen:
                uf.union(i, seen[m])
            else:
                seen[m] = i
        ok = [i for i, h in enumerate(hashes) if h is not None]
        if ok and thresh >= 0:
            H = np.packbits(np.stack([hashes[i] for i in ok]), axis=1)          # (n, 8) bytes
            pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)
            for a in range(len(ok)):
                dist = pop[np.bitwise_xor(H[a], H[a + 1:])].sum(1)
                for off in np.where(dist <= thresh)[0]:
                    uf.union(ok[a], ok[a + 1 + off])
        for i, r in enumerate(xs):
            groups[r.id] = f"{brand}|{label}|{uf.find(i)}"
    return groups
