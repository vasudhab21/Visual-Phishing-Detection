#!/usr/bin/env python3
"""
Channel diagnostics for the evaluation section.

Point-biserial correlation of each fused channel with the true-brand label, and
the channel-to-channel correlation matrix. This is what supports the claims
that Branch C is orthogonal and that emd_vs is redundant with d_global, so the
numbers should come from the same protocol as the rest of the results rather
than from an earlier run.

    python scripts/channel_diagnostics.py --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from visionphish.branches import GlobalEncoder                      # noqa: E402
from visionphish.data import load_index                            # noqa: E402
from visionphish.decide import FEATURE_NAMES                       # noqa: E402
from visionphish.dedup import visual_split                         # noqa: E402
from visionphish.pipeline import (BrandReference, build_feature_tensor,  # noqa: E402
                                  embed_logos, flatten_for_fusion)
from visionphish.stages import resolve_detector                    # noqa: E402

import run_benchmark as RB                                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="artifacts/index.json")
    ap.add_argument("--cache", default="artifacts/dupcache_p0_c220.json")
    ap.add_argument("--out", default="artifacts/paper/channel_diagnostics.json")
    ap.add_argument("--brands", type=int, default=24)
    ap.add_argument("--ref-only", type=int, default=100)
    ap.add_argument("--unseen", type=int, default=6)
    ap.add_argument("--ref", type=int, default=16)
    ap.add_argument("--query", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    S = load_index(args.index)
    groups = {k: int(v) for k, v in json.loads(Path(args.cache).read_text()).items()}
    pool = [s for s in S if s.sample_id in groups]
    detector, src = resolve_detector("annotations")
    enc = GlobalEncoder()

    evaluated, ref_only, unseen, _ = RB.select_brands(
        pool, groups, args.ref, args.query, args.brands, args.ref_only, args.unseen)
    ref_list = evaluated + ref_only
    rs, qs, _ = visual_split(pool, groups, ref_list, args.ref, args.query,
                             seed=args.seed)
    RB.log(f"  {len(rs)} reference / {len(qs)} query pages, "
           f"{len(ref_list)} brands")

    rp = RB.profile_all(rs, detector, src, "references")
    qp = RB.profile_all(qs, detector, src, "queries")
    embed_logos(rp, enc)
    embed_logos(qp, enc)

    reference = BrandReference(rp, ref_list, {})
    X, meta = build_feature_tensor(qp, reference, enc, log=lambda *_: None)
    rows, y, _, _ = flatten_for_fusion(X, meta, ref_list)

    n = len(FEATURE_NAMES)
    F = rows[:, :n]

    # Point-biserial correlation with the label, computed on available entries.
    lab, avail = {}, {}
    for i, nm in enumerate(FEATURE_NAMES):
        v = F[:, i]
        m = np.isfinite(v)
        avail[nm] = float(m.mean())
        lab[nm] = float(np.corrcoef(v[m], y[m])[0, 1]) if m.sum() > 2 else float("nan")

    # Channel-to-channel correlation on pairwise-available rows.
    C = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            m = np.isfinite(F[:, i]) & np.isfinite(F[:, j])
            if m.sum() > 2:
                C[i, j] = np.corrcoef(F[m, i], F[m, j])[0, 1]

    strongest = {}
    for i, nm in enumerate(FEATURE_NAMES):
        off = [(abs(C[i, j]), FEATURE_NAMES[j], float(C[i, j]))
               for j in range(n) if j != i and np.isfinite(C[i, j])]
        if off:
            a, bn, bv = max(off)
            strongest[nm] = {"with": bn, "r": bv}

    out = {"seed": args.seed, "n_rows": int(len(rows)),
           "label_correlation": lab, "availability": avail,
           "channel_matrix": {FEATURE_NAMES[i]: {FEATURE_NAMES[j]: (
               None if not np.isfinite(C[i, j]) else float(C[i, j]))
               for j in range(n)} for i in range(n)},
           "strongest_inter_channel": strongest}
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"\n{'channel':<12}{'avail':>8}{'r(label)':>11}   strongest inter-channel")
    print("-" * 64)
    for nm in FEATURE_NAMES:
        s = strongest.get(nm, {})
        print(f"{nm:<12}{avail[nm]*100:>7.0f}%{lab[nm]:>11.3f}   "
              f"{s.get('with','-'):<11} r={s.get('r',float('nan')):+.2f}")
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
