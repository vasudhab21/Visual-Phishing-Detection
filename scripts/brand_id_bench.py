#!/usr/bin/env python3
"""
Brand identification test bench: which page does this phishing page imitate?

    python scripts/brand_id_bench.py --seeds 0 1 2 3 4

Compares, on identical splits (duplicate groups never span bank / calibration / test):
  kNN-fixed   current detector: nearest reference per channel, fixed weights
  kNN-tuned   same channels, weights tuned on calibration pages
  probe       linear classifier (logistic regression) on page+header+logo vectors of the bank
  text        brand names written in the page's HTML (title + visible text)
  combined    kNN-tuned + probe + text, mixing weights tuned on calibration pages
Calibration pages tune; test pages are scored once.
"""

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from phish_detect import (emb_vec, load_all, load_domains, text_scores)  # noqa: E402
from rp_fast import Bank, Cache, Dino, fuse, ranks, tune, zrow                  # noqa: E402


def text_matrix(rows, known, domains_of):
    """graded text evidence (phrases, <title>, links to the brand's own domain)"""
    return text_scores(rows, known, domains_of)


def probe_scores(bank_rows, q_rows, cache, B, C=0.5, qv="clean"):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Xb = np.stack([emb_vec(cache.get(r["path"], "clean")) for r in bank_rows])
    yb = np.array([r["bi"] for r in bank_rows])
    sc = StandardScaler().fit(Xb)
    lr = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Xb), yb)
    Xq = np.stack([emb_vec(cache.get(r["path"], qv)) for r in q_rows])
    P = np.full((len(q_rows), B), -30.0, np.float32)
    P[:, lr.classes_] = np.log(np.clip(lr.predict_proba(sc.transform(Xq)), 1e-12, 1))
    return P


def combine(parts, w):
    return sum(w[k] * zrow(np.nan_to_num(parts[k], nan=-9)) if k != "text" else w[k] * parts[k]
               for k in w)


def tune_mix(parts, y, grid_knn=(1.0,), grid_probe=(0, .25, .5, .75, 1, 1.5),
             grid_text=(0, .5, 1, 1.5, 2, 3)):
    best = None
    for a in grid_knn:
        for b in grid_probe:
            for c in grid_text:
                w = {"knn": a, "probe": b, "text": c}
                r = ranks(combine(parts, w), y)
                key = ((r == 0).mean(), (1 / (r + 1)).mean())
                if best is None or key > best[0]:
                    best = (key, w)
    return best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/phishpedia_clean/manifest_mac.csv")
    ap.add_argument("--refs", default="data/references")
    ap.add_argument("--benign", default="data/benign")
    ap.add_argument("--domains", default="data/brand_domains.csv")
    ap.add_argument("--arch", default="vits14")
    ap.add_argument("--logos", type=int, default=3)
    ap.add_argument("--ref", type=int, default=20)
    ap.add_argument("--q", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", default="artifacts/brand_id")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    domains_of = load_domains(a.domains)
    a.benign = "/nonexistent"                      # not needed here
    phish, reals, _ = load_all(a, domains_of)
    known = sorted(b for b in domains_of if b in phish and len(phish[b]) >= 4)
    cache = Cache(ROOT / "cache" / f"fast_dinov2_{a.arch}.pkl", Dino(a.arch), a.logos)
    B = len(known)
    res = defaultdict(list)
    fixed = {"logo_centred": 0.4, "page": 0.3, "header": 0.3}

    for seed in a.seeds:
        rng = random.Random(seed)
        bank_rows, cal, te = [], [], []
        for b in known:
            gs = sorted(phish[b].values(), key=lambda m: m[0]["path"])
            rng.shuffle(gs)
            reps = [sorted(m, key=lambda r: r["path"])[0] for m in gs]
            nq = min(a.q, len(reps) // 2)
            q = [dict(r, bi=known.index(b)) for r in reps[:nq]]
            cal += q[: nq // 2]; te += q[nq // 2:]
            bank_rows += [dict(r, bi=known.index(b)) for r in reps[nq:nq + a.ref]]
            for kind, rs in reals.get(b, {}).items():
                bank_rows += [dict(r, bi=known.index(b)) for r in rs]
        cache.fill([(r["path"], "clean") for r in bank_rows + cal + te], "page views")
        ok = lambda rs: [r for r in rs if cache.get(r["path"], "clean") is not None]
        bank_rows, cal, te = ok(bank_rows), ok(cal), ok(te)
        bank = Bank(known, [(r["bi"], r["path"], cache.get(r["path"], "clean")) for r in bank_rows])
        yc = np.array([r["bi"] for r in cal]); yt = np.array([r["bi"] for r in te])
        chc = bank.score([cache.get(r["path"], "clean") for r in cal])
        cht = bank.score([cache.get(r["path"], "clean") for r in te])

        w_t = tune(chc, yc, ["logo", "page", "header"])
        Pc, Pt = probe_scores(bank_rows, cal, cache, B), probe_scores(bank_rows, te, cache, B)
        Tc, Tt = text_matrix(cal, known, domains_of), text_matrix(te, known, domains_of)
        parts_c = {"knn": fuse(chc, w_t), "probe": Pc, "text": Tc}
        parts_t = {"knn": fuse(cht, w_t), "probe": Pt, "text": Tt}
        w_mix = tune_mix(parts_c, yc)

        methods = {
            "kNN-fixed (current)": fuse(cht, fixed),
            "kNN-tuned": parts_t["knn"],
            "probe": Pt,
            "text only": Tt + 1e-3 * zrow(parts_t["knn"]),      # text, ties broken by kNN
            "kNN-tuned + text": combine(parts_t, {"knn": 1, "probe": 0, "text": w_mix["text"] or 1}),
            "combined (kNN + probe + text)": combine(parts_t, w_mix),
        }
        line = []
        for name, S in methods.items():
            r = ranks(S, yt)
            res[name].append(((r == 0).mean(), (r < 3).mean()))
            line.append(f"{name.split(' (')[0]} {100*(r == 0).mean():.1f}")
        cov = (Tt.sum(1) > 0).mean()
        res["_text_coverage"].append((cov, 0))
        print(f"seed {seed}: n_test {len(te)}  {B} brands | " + " | ".join(line)
              + f" | text names a brand on {100*cov:.0f}% | weights {w_t} mix {w_mix}", flush=True)

    L = ["# Brand identification - method comparison", "",
         f"{B} target brands, seeds {a.seeds}, test = held-out phishing pages (one per duplicate group). "
         "Bank = up to %d phishing groups per brand + every captured real page of the brand." % a.ref, "",
         "| Method | Top-1 | sd | Top-3 |", "|---|---|---|---|"]
    for name, v in res.items():
        if name.startswith("_"):
            continue
        t1 = np.array([x[0] for x in v]); t3 = np.array([x[1] for x in v])
        L.append(f"| {name} | {100*t1.mean():.1f}% | {100*t1.std():.1f} | {100*t3.mean():.1f}% |")
    L.append(f"\nThe page's HTML names a target brand on {100*np.mean([x[0] for x in res['_text_coverage']]):.0f}% of test pages.")
    (out / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
