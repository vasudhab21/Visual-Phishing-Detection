#!/usr/bin/env python3
"""
Logo-first, embedding-cached brand identification (fast pipeline).

    python scripts/rp_fast.py --manifest data/phishpedia_clean/manifest.csv --out artifacts/fast

Why this design
  * The logo identifies a brand far better than the page layout does (logo-matching systems
    such as Phishpedia report 95%+). The dataset ships the boxes of a trained logo detector
    (yolo_coords.txt), so each page gives up to 3 logo crops.
  * Each crop (whole page, header strip, logo boxes) becomes ONE DINOv2 vector
    (CLS token + mean patch token). Five forward passes per page instead of patch-by-patch
    matching: minutes instead of hours on a laptop CPU.
  * Vectors are computed once and cached on disk; every seed, protocol and figure reuses them.
    An interrupted run resumes where it stopped.
  * Brand score per channel = best cosine match among that brand's reference pages
    (references are distinct duplicate groups). Channels are z-scored per page and combined
    with weights tuned on the calibration split only.
  * Robustness: a logo or header that has been erased or blanked is detected (flat crop) and
    dropped, so the remaining channels decide.

Evaluation hygiene
  * Duplicate groups from scripts/rp_clean.py: a group is wholly in references, calibration
    or test, never split. Each test group counts once.
  * Weights, logo-scoring variant and abstention threshold are chosen on calibration pages;
    test pages are scored once.
  * 3 seeds re-draw the split (and which brands are held out as unseen).
"""

import argparse
import csv
import json
import pickle
import random
import sys
import time
import warnings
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

from regionphish import augment                                   # noqa: E402
from regionphish.encoders import _fit                             # noqa: E402
from regionphish.regions import HEADER_FRAC, logo_candidates, read_page   # noqa: E402
from visionphish.metrics import auc, bootstrap_ci, paired_test, roc_curve  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

VARIANTS = ["clean", "logo_removal", "colour_shift", "rescale", "blur_noise", "header_blank"]
SIZES = {"page": (224, 168), "header": (448, 70), "logo": (168, 168)}
FLAT = 4.0                                  # grey-level std below which a crop counts as erased

# colours (validated reference palette, light mode)
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
BASE, C1, C2, C3 = "#9c9c9c", "#257de0", "#f47230", "#00b894"


# --------------------------------------------------------------------------- encoders
class Dino:
    def __init__(self, arch="vits14", batch=32):
        import torch
        self.t = torch
        self.dev = ("cuda" if torch.cuda.is_available()
                    else "mps" if torch.backends.mps.is_available() else "cpu")   # Apple GPU ~2x CPU
        self.m = torch.hub.load("facebookresearch/dinov2", f"dinov2_{arch}").eval().to(self.dev)
        self.batch = batch
        self.name = f"DINOv2 {arch} ({self.dev})"
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

    def __call__(self, imgs):
        t, out = self.t, []
        for i in range(0, len(imgs), self.batch):
            x = t.from_numpy(np.stack(imgs[i:i + self.batch])).to(self.dev).permute(0, 3, 1, 2).float() / 255
            with t.no_grad():
                f = self.m.forward_features((x - self.mean) / self.std)
            c = t.nn.functional.normalize(f["x_norm_clstoken"], dim=-1)
            p = t.nn.functional.normalize(f["x_norm_patchtokens"].mean(1), dim=-1)
            out.append(t.nn.functional.normalize(t.cat([c, p], -1), dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)


class Handcrafted:
    """tiny stand-in (colour histogram + 16x16 grey); for smoke tests only"""
    name = "handcrafted"

    def __call__(self, imgs):
        out = []
        for im in imgs:
            g = cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (16, 16)).astype(np.float32).ravel()
            g = (g - g.mean()) / (g.std() + 1e-6)
            hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
            h = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
            v = np.concatenate([g / 16, h / (h.sum() + 1e-6) * 4])
            out.append(v / (np.linalg.norm(v) + 1e-9))
        return np.stack(out).astype(np.float32)


# --------------------------------------------------------------------------- crops + cache
def crops_of(path, variant, k):
    """-> dict of crops for one page view (or None if unreadable)."""
    rgb, boxes = read_page(path, boxes=True, max_logos=k)
    if rgb is None:
        return None
    src = "detector"
    if variant == "upload":                  # what a user upload looks like: no stored boxes
        boxes, src = logo_candidates(rgb)[:k], "heuristic"
    elif not boxes:
        boxes, src = logo_candidates(rgb)[:1], "heuristic"
    img = rgb if variant == "upload" else augment.apply(variant, rgb, boxes)
    h, w = img.shape[:2]
    hdr = img[: max(14, int(HEADER_FRAC * h))]
    out = {"page": cv2.resize(img, SIZES["page"], interpolation=cv2.INTER_AREA),
           "header": cv2.resize(hdr, SIZES["header"], interpolation=cv2.INTER_AREA),
           "hvalid": float(cv2.cvtColor(hdr, cv2.COLOR_RGB2GRAY).std()) >= FLAT,
           "logos": [], "valid": [], "boxes": [], "src": src}
    for x1, y1, x2, y2 in boxes[:k]:
        pad = int(0.08 * max(x2 - x1, y2 - y1))
        c = img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
        if c.size == 0:
            continue
        out["logos"].append(_fit(c, SIZES["logo"], "logo"))
        out["valid"].append(float(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY).std()) >= FLAT)
        out["boxes"].append((x1, y1, x2, y2))
    return out


def portable_key(path, v):
    """machine-independent cache key: the last two path parts (sample folder + file name), so
    embeddings computed on Windows (D:\\phishpedia_full\\...) are reused on the Mac and vice versa.
    Benign pages live under b00/, b01/... so the folder name already carries the site + time."""
    parts = str(path).replace("\\", "/").rstrip("/").split("/")
    return "/".join(parts[-2:]) + "|" + v


class Cache:
    def __init__(self, path, enc, k):
        self.path, self.enc, self.k = Path(path), enc, k
        raw = pickle.loads(self.path.read_bytes()) if self.path.is_file() else {}
        self.d = {}
        for key, val in raw.items():          # migrate old absolute-path keys; keep the non-None one
            p, _, v = key.rpartition("|")
            nk = portable_key(p, v)
            if self.d.get(nk) is None:
                self.d[nk] = val

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(self.d, protocol=4))
        tmp.replace(self.path)

    def get(self, path, v):
        return self.d.get(portable_key(path, v))

    def fill(self, keys, label):
        todo = [kv for kv in dict.fromkeys(keys) if portable_key(*kv) not in self.d]
        if not todo:
            return
        print(f"  embedding {len(todo)} {label} (cached: {len(self.d)})", flush=True)
        t0, done, chunk = time.perf_counter(), 0, 16
        for i in range(0, len(todo), chunk):
            part = todo[i:i + chunk]
            cs = [crops_of(p, v, self.k) for p, v in part]
            pages = [c["page"] for c in cs if c]
            heads = [c["header"] for c in cs if c]
            logos = [l for c in cs if c for l in c["logos"]]
            if not pages:
                for p, v in part:
                    self.d[portable_key(p, v)] = None
                done += len(part)
                continue
            Ep, Eh = self.enc(pages), self.enc(heads)
            El = self.enc(logos) if logos else np.zeros((0, 1), np.float32)
            ip = il = 0
            for (p, v), c in zip(part, cs):
                if c is None:
                    self.d[portable_key(p, v)] = None
                    continue
                n = len(c["logos"])
                self.d[portable_key(p, v)] = {"page": Ep[ip].astype(np.float16), "header": Eh[ip].astype(np.float16),
                                      "hvalid": c["hvalid"], "logos": El[il:il + n].astype(np.float16),
                                      "valid": np.array(c["valid"], bool), "boxes": c["boxes"], "src": c["src"]}
                ip += 1
                il += n
            done += len(part)
            if done % 160 < chunk or done == len(todo):
                el = time.perf_counter() - t0
                print(f"    {done}/{len(todo)}  ({el/60:.1f} min, ~{el/done*(len(todo)-done)/60:.0f} min left)", flush=True)
                self.save()
        self.save()


# --------------------------------------------------------------------------- scoring
class Bank:
    """reference vectors of the known brands"""

    def __init__(self, brands, refs):            # refs: list of (brand index, path, emb)
        self.B = len(brands)
        P, Pb, H, Hb, L, Lb, self.Lsrc = [], [], [], [], [], [], []
        for bi, path, e in refs:
            P.append(e["page"]); Pb.append(bi)
            if e["hvalid"]:
                H.append(e["header"]); Hb.append(bi)
            for j, ok in enumerate(e["valid"]):
                if ok:
                    L.append(e["logos"][j]); Lb.append(bi); self.Lsrc.append((path, j))
        f = lambda X: np.stack(X).astype(np.float32) if X else np.zeros((0, 1), np.float32)
        self.P, self.H, self.L = f(P), f(H), f(L)
        cols = lambda b_: [np.where(np.array(b_) == b)[0] for b in range(self.B)]
        self.Pc, self.Hc, self.Lc = cols(Pb), cols(Hb), cols(Lb)

    def _pb(self, S, cols):
        out = np.full((S.shape[0], self.B), np.nan, np.float32)
        for b, c in enumerate(cols):
            if len(c):
                out[:, b] = S[:, c].max(1)
        return out

    def score(self, embs):
        """embs: list of query embeddings -> dict channel -> (n, B)"""
        n = len(embs)
        Qp = np.stack([e["page"] for e in embs]).astype(np.float32)
        Qh = np.stack([e["header"] for e in embs]).astype(np.float32)
        ch = {"page": self._pb(Qp @ self.P.T, self.Pc)}
        hd = self._pb(Qh @ self.H.T, self.Hc) if len(self.H) else np.full((n, self.B), np.nan, np.float32)
        hd[[not e["hvalid"] for e in embs]] = np.nan
        ch["header"] = hd
        for v in ("logo_top1", "logo_max", "logo_centred"):
            ch[v] = np.full((n, self.B), np.nan, np.float32)
        for i, e in enumerate(embs):
            Q = e["logos"][e["valid"]].astype(np.float32) if len(e["logos"]) else np.zeros((0, 1))
            if not len(Q) or not len(self.L):
                continue
            M = self._pb(Q @ self.L.T, self.Lc)
            ch["logo_top1"][i] = M[0]
            ch["logo_max"][i] = np.nanmax(M, 0)
            ch["logo_centred"][i] = np.nanmax(M - np.nanmean(M, 1, keepdims=True), 0)
        return ch

    def best_logo_match(self, e, b):
        """(query box index, reference path, reference box index, cosine) for brand b"""
        Q = e["logos"].astype(np.float32)
        c = self.Lc[b]
        if not len(Q) or not len(c):
            return None
        S = Q @ self.L[c].T
        S[~e["valid"]] = -9
        k, j = np.unravel_index(np.argmax(S), S.shape)
        return int(k), self.Lsrc[c[j]][0], self.Lsrc[c[j]][1], float(S[k, j])


def zrow(X):
    mu = np.nanmean(X, 1, keepdims=True)
    sd = np.nanstd(X, 1, keepdims=True)
    return (X - mu) / (sd + 1e-6)


def fuse(ch, w):
    """weighted sum of per-page z-scored channels. A channel missing on a page (erased logo,
    blanked header) is skipped; if every weighted channel is missing, the method's remaining
    channels (weight 0 after tuning) take over with equal weight."""
    n, B = ch["page"].shape
    Zs = {c: zrow(ch[c]) for c in w}
    ok = {c: ~np.isnan(Z).all(1) for c, Z in Zs.items()}
    num, den = np.zeros((n, B)), np.zeros(n)
    for c, wc in w.items():
        if wc > 0:
            num += wc * np.where(ok[c][:, None], np.nan_to_num(Zs[c], nan=-3.0), 0)
            den += wc * ok[c]
    empty = den == 0
    if empty.any():
        for c, wc in w.items():
            if wc <= 0:
                num[empty] += np.where(ok[c][empty][:, None], np.nan_to_num(Zs[c][empty], nan=-3.0), 0)
                den[empty] += ok[c][empty]
    return num / np.maximum(den, 1e-9)[:, None]


def ranks(S, y):
    """rank of the true brand; ties are broken against it (a page with no usable evidence,
    where every brand scores the same, counts as wrong)"""
    S = np.nan_to_num(S, nan=-1e9)
    t = S[np.arange(len(y)), y][:, None]
    return (S > t).sum(1) + (S == t).sum(1) - 1


def margin(S):
    S = np.sort(np.nan_to_num(S, nan=-1e9), 1)
    return S[:, -1] - S[:, -2]


def tune(ch_cal, y_cal, channels, step=0.1):
    """grid over the weight simplex (and logo variant); maximise calibration top-1, then MRR"""
    best = None
    logo_vs = ["logo_top1", "logo_max", "logo_centred"] if any(c == "logo" for c in channels) else [None]
    grid = np.round(np.arange(0, 1 + 1e-9, step), 2)
    for lv in logo_vs:
        names = [lv if c == "logo" else c for c in channels]
        for ws in _simplex(len(names), grid):
            w = dict(zip(names, ws))
            r = ranks(fuse(ch_cal, w), y_cal)
            key = ((r == 0).mean(), (1 / (r + 1)).mean())
            if best is None or key > best[0]:
                best = (key, w)
    return best[1]


def _simplex(n, grid):
    """every n-tuple of grid values that sums to 1"""
    import itertools
    for t in itertools.product(grid, repeat=n):
        if abs(sum(t) - 1) < 1e-6:
            yield tuple(float(x) for x in t)


def selective_tau(conf, correct, target):
    o = np.argsort(-conf)
    acc = np.cumsum(correct[o]) / np.arange(1, len(o) + 1)
    ok = np.where(acc >= target)[0]
    return float(conf[o][ok.max()]) if len(ok) else float("inf")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/phishpedia_clean/manifest.csv")
    ap.add_argument("--out", default="artifacts/fast")
    ap.add_argument("--encoder", default="dinov2", choices=["dinov2", "handcrafted"])
    ap.add_argument("--arch", default="vits14", help="DINOv2 size: vits14 (fast) or vitb14 (stronger, ~3x slower)")
    ap.add_argument("--cache", default=None, help="embedding cache file (default cache/fast_<encoder>_<arch>.pkl)")
    ap.add_argument("--logos", type=int, default=3, help="detector boxes per page used as logo candidates")
    ap.add_argument("--brands", type=int, default=0, help="known brands to evaluate (0 = every eligible brand)")
    ap.add_argument("--unseen", type=int, default=5)
    ap.add_argument("--ref", type=int, default=8, help="references per brand in the main protocol")
    ap.add_argument("--ref-max", type=int, default=20, help="references per brand in the extended protocol")
    ap.add_argument("--q-cal", type=int, default=6)
    ap.add_argument("--q-test", type=int, default=8)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--robust-seeds", type=int, nargs="+", default=[0],
                    help="seeds whose test pages are also scored under the 5 manipulations")
    ap.add_argument("--target", type=float, default=0.95, help="accuracy target for abstention")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    enc = Dino(a.arch) if a.encoder == "dinov2" else Handcrafted()
    cache = Cache(a.cache or ROOT / "cache" / f"fast_{a.encoder}_{a.arch}.pkl", enc, a.logos)

    # ---- data: one representative per duplicate group
    groups = defaultdict(lambda: defaultdict(list))
    with open(a.manifest, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            groups[row["brand"]][row.get("group") or row["id"]].append(row["path"])
    rep = {b: sorted(min(m) for m in gs.values()) for b, gs in groups.items()}
    need = a.q_test + a.q_cal + a.ref
    eligible = sorted(b for b, g in rep.items() if len(g) >= need)
    print(f"{sum(len(g) for g in rep.values())} distinct pages, {len(rep)} brands; "
          f"{len(eligible)} brands have >= {need} distinct pages", flush=True)
    if len(eligible) < a.unseen + 3:
        sys.exit("too few eligible brands; lower --ref / --q-cal / --q-test")

    protocols = {"main": a.ref, "extended": a.ref_max}
    METHODS = [("W0  whole-page embedding (baseline)", ["page"]),
               ("Header strip only", ["header"]),
               ("Logo only (detector boxes)", ["logo"]),
               ("Logo + page", ["logo", "page"]),
               ("FULL  logo + page + header", ["logo", "page", "header"])]
    res = {"encoder": enc.name, "seeds": a.seeds, "protocols": {}, "settings": vars(a)}
    pooled = {p: defaultdict(lambda: {"r": [], "seed": []}) for p in protocols}
    conf_pool = {p: {} for p in protocols}
    robust = defaultdict(lambda: defaultdict(list))
    openset = defaultdict(list)
    preds, weights_log, gallery = [], defaultdict(list), None
    brand_hits = defaultdict(lambda: [0, 0])
    confusions = Counter()
    n_brands = []

    for seed in a.seeds:
        rng = random.Random(seed)
        el = eligible[:]
        rng.shuffle(el)
        unseen = el[:a.unseen]
        known = sorted(el[a.unseen:])
        if a.brands:
            known = sorted(rng.sample(known, min(a.brands, len(known))))
        n_brands.append(len(known))
        split = {}
        for b in known:
            g = rep[b][:]
            rng.shuffle(g)
            split[b] = (g[:a.q_test], g[a.q_test:a.q_test + a.q_cal], g[a.q_test + a.q_cal:a.q_test + a.q_cal + a.ref_max])
        un_q = [p for b in unseen for p in rng.sample(rep[b], min(a.q_test, len(rep[b])))]
        print(f"\n--- seed {seed}: {len(known)} known brands (chance {100/len(known):.1f}%), "
              f"{len(unseen)} unseen, refs {a.ref} / up to {a.ref_max} per brand", flush=True)

        keys = [(p, "clean") for b in known for part in split[b] for p in part] + [(p, "clean") for p in un_q]
        cache.fill(keys, "page views")
        if seed in a.robust_seeds:
            cache.fill([(p, v) for b in known for p in split[b][0] for v in VARIANTS[1:]], "manipulated test views")

        bi = {b: i for i, b in enumerate(known)}

        def emb_list(paths, v="clean"):
            es = [(p, cache.get(p, v)) for p in paths]
            return [(p, e) for p, e in es if e is not None]

        for proto, nref in protocols.items():
            refs = [(bi[b], p, e) for b in known for p, e in emb_list(split[b][2][:nref])]
            bank = Bank(known, refs)
            cal = [(bi[b], p, e) for b in known for p, e in emb_list(split[b][1])]
            te = [(bi[b], p, e) for b in known for p, e in emb_list(split[b][0])]
            y_cal = np.array([x[0] for x in cal])
            y_te = np.array([x[0] for x in te])
            ch_cal = bank.score([x[2] for x in cal])
            ch_te = bank.score([x[2] for x in te])
            for name, chs in METHODS:
                w = tune(ch_cal, y_cal, chs)
                weights_log[(proto, name)].append(w)
                S = fuse(ch_te, w)
                r = ranks(S, y_te)
                pooled[proto][name]["r"] += r.tolist()
                pooled[proto][name]["seed"] += [seed] * len(r)
                if name.startswith("FULL") or name.startswith("W0"):
                    Sc = fuse(ch_cal, w)
                    rc = ranks(Sc, y_cal)
                    conf_pool[proto].setdefault(name, {"cal": ([], []), "test": ([], [])})
                    conf_pool[proto][name]["cal"][0].extend(margin(Sc)); conf_pool[proto][name]["cal"][1].extend(rc == 0)
                    conf_pool[proto][name]["test"][0].extend(margin(S)); conf_pool[proto][name]["test"][1].extend(r == 0)
                if name.startswith("FULL"):
                    pr = np.nan_to_num(S, nan=-1e9).argmax(1)
                    for (yb, p, e), yy, pp, rr, cc in zip(te, y_te, pr, r, margin(S)):
                        preds.append([seed, proto, p, known[yy], known[pp], int(rr == 0), round(float(cc), 4)])
                        if proto == "main":
                            brand_hits[known[yy]][0] += int(rr == 0)
                            brand_hits[known[yy]][1] += 1
                            if rr:
                                confusions[(known[yy], known[pp])] += 1
                    if proto == "main" and gallery is None:
                        gallery = (bank, known, te, pr, r)
                    if proto == "main":
                        # open set: unseen brands vs known test pages
                        un = [e for _, e in emb_list(un_q)]
                        if un:
                            ch_un = bank.score(un)
                            S_un = fuse(ch_un, w)
                            for nm, kn, uu in [("fused margin", margin(S), margin(S_un)),
                                               ("best logo cosine", np.nan_to_num(np.nanmax(ch_te["logo_max"], 1), nan=0),
                                                np.nan_to_num(np.nanmax(ch_un["logo_max"], 1), nan=0)),
                                               ("best page cosine", np.nanmax(ch_te["page"], 1), np.nanmax(ch_un["page"], 1))]:
                                openset[nm].append((kn, uu))
            if proto == "main" and seed in a.robust_seeds:
                wF = weights_log[("main", METHODS[-1][0])][-1]
                for v in VARIANTS:
                    tv = [(bi[b], p, e) for b in known for p, e in emb_list(split[b][0], v)]
                    yv = np.array([x[0] for x in tv])
                    chv = bank.score([x[2] for x in tv])
                    for name, chs in METHODS:
                        if name.startswith(("W0", "Logo only", "FULL", "Header")):
                            w = weights_log[("main", name)][-1]
                            robust[name][v] += (ranks(fuse(chv, w), yv) == 0).tolist()

    # ---------------------------------------------------------------- summarise
    def summ(proto):
        rows = []
        base = np.array(pooled[proto][METHODS[0][0]]["r"]) == 0
        for name, _ in METHODS:
            r = np.array(pooled[proto][name]["r"])
            s = np.array(pooled[proto][name]["seed"])
            c1 = (r == 0).astype(float)
            row = {"name": name, "n": int(len(r)), "top1": c1.mean(), "ci": bootstrap_ci(c1),
                   "top3": (r < 3).mean(), "top5": (r < 5).mean(), "mrr": float((1 / (r + 1)).mean()),
                   "per_seed": [float(c1[s == k].mean()) for k in a.seeds]}
            if name != METHODS[0][0]:
                t = paired_test(c1, base.astype(float))
                row["delta"], row["p"] = t["mean_difference"], t["p_value"]
            rows.append(row)
        return rows

    for proto, nref in protocols.items():
        rows = summ(proto)
        sel = {}
        for name, d in conf_pool[proto].items():
            cc, kc = np.array(d["cal"][0]), np.array(d["cal"][1], float)
            ct, kt = np.array(d["test"][0]), np.array(d["test"][1], float)
            tau = selective_tau(cc, kc, a.target)
            acc = kt[ct >= tau]
            sel[name] = {"tau": tau, "coverage": float((ct >= tau).mean()),
                         "accuracy": float(acc.mean()) if len(acc) else None,
                         "curve": (ct.tolist(), kt.tolist())}
        res["protocols"][proto] = {"refs_per_brand": nref, "methods": rows, "selective": sel,
                                   "weights": {k[1]: v for k, v in weights_log.items() if k[0] == proto}}

    rob = {name: {v: float(np.mean(x)) for v, x in d.items()} for name, d in robust.items()}
    res["robustness"] = rob
    os_rows = {}
    for nm, lst in openset.items():
        kn = np.concatenate([x[0] for x in lst]); uu = np.concatenate([x[1] for x in lst])
        y = np.r_[np.zeros(len(kn)), np.ones(len(uu))]
        s = -np.r_[kn, uu]                                       # low confidence = unseen
        fpr, tpr, _ = roc_curve(y, s)
        thr = np.percentile(kn, 5)                               # keep 95% of known pages
        os_rows[nm] = {"auroc": auc(fpr, tpr), "unseen_rejected_at_95pct_known_kept": float((uu < thr).mean()),
                       "n_known": int(len(kn)), "n_unseen": int(len(uu))}
    res["open_set"] = os_rows
    res["per_brand"] = {b: h[0] / h[1] for b, h in sorted(brand_hits.items(), key=lambda x: x[1][0] / x[1][1])}
    res["confusions"] = [[a_, b_, n] for (a_, b_), n in confusions.most_common(10)]
    src = Counter(e["src"] for e in cache.d.values() if e)
    res["logo_source"] = dict(src)
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w_ = csv.writer(fh)
        w_.writerow(["seed", "protocol", "page", "true_brand", "predicted", "correct", "confidence_margin"])
        w_.writerows(preds)

    # ---------------------------------------------------------------- report
    nb = int(np.mean(n_brands))
    L = ["# Logo-first brand identification - results", "",
         f"Encoder {enc.name}; {nb} known brands per seed (chance {100/nb:.1f}%), {a.unseen} unseen brands; "
         f"seeds {a.seeds}; {a.q_test} test and {a.q_cal} calibration groups per brand. "
         f"Logo crops from the dataset's detector boxes on {100*src['detector']/max(1,sum(src.values())):.0f}% of page views "
         "(heuristic otherwise). Every number is on test pages never used for tuning; "
         "a duplicate group never spans two splits.", ""]
    for proto in protocols:
        P_ = res["protocols"][proto]
        L += [f"## Brand identification, {P_['refs_per_brand']} reference pages per brand "
              f"({'same protocol as the region model' if proto == 'main' else 'all spare groups as references'})", "",
              "| Method | Top-1 | 95% CI | Top-3 | Top-5 | MRR | per seed | vs W0 | p |", "|---|---|---|---|---|---|---|---|---|"]
        for r in P_["methods"]:
            ps = " / ".join(f"{x*100:.0f}" for x in r["per_seed"])
            d = f"{r['delta']*100:+.1f}" if "delta" in r else "-"
            p = (f"{r['p']:.3f}" if r["p"] >= 0.001 else "<0.001") if "p" in r else "-"
            L.append(f"| {r['name']} | **{r['top1']*100:.1f}** | [{r['ci'][0]*100:.1f}, {r['ci'][1]*100:.1f}] | "
                     f"{r['top3']*100:.1f} | {r['top5']*100:.1f} | {r['mrr']:.3f} | {ps} | {d} | {p} |")
        L.append("")
        for name, s in P_["selective"].items():
            if s["accuracy"] is not None:
                L.append(f"- Abstention ({name.split('  ')[0]}): threshold set on calibration for {a.target*100:.0f}% accuracy "
                         f"-> answers {s['coverage']*100:.1f}% of test pages at {s['accuracy']*100:.1f}% accuracy.")
            else:
                L.append(f"- Abstention ({name.split('  ')[0]}): the {a.target*100:.0f}% target was not reachable on calibration.")
        L.append("")
    if rob:
        L += [f"## Robustness (seed {a.robust_seeds}, main protocol, weights tuned on clean calibration pages only)", "",
              "| Method | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
        for name, d in rob.items():
            L.append(f"| {name} | " + " | ".join(f"{d[v]*100:.1f}" for v in VARIANTS) + " |")
        L.append("")
    if os_rows:
        L += ["## Unseen brands (no references at all)", "",
              "| Confidence signal | AUROC known vs unseen | unseen rejected when 95% of known pages are kept |", "|---|---|---|"]
        for nm, r in os_rows.items():
            L.append(f"| {nm} | {r['auroc']:.3f} | {r['unseen_rejected_at_95pct_known_kept']*100:.1f}% |")
        L.append("")
    L += ["## Hardest brands (FULL, main protocol)", ""]
    for b, acc in list(res["per_brand"].items())[:8]:
        L.append(f"- {b}: {acc*100:.0f}%")
    L += ["", "## Most frequent confusions (true -> predicted)", ""]
    for a_, b_, n in res["confusions"]:
        L.append(f"- {a_} -> {b_}: {n}")
    L += ["", "## Tuned fusion weights (main protocol, per seed)", ""]
    for name, ws in res["protocols"]["main"]["weights"].items():
        L.append(f"- {name}: " + "; ".join(", ".join(f"{k} {v:.1f}" for k, v in w.items() if v > 0) for w in ws))
    (out / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L), flush=True)

    figures(res, out, protocols, METHODS, a, rob)
    if gallery:
        draw_gallery(gallery, cache, out)
    print(f"\nsaved to {out}/  (results.md, results.json, predictions.csv, fig_*.png)")


# --------------------------------------------------------------------------- figures
def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figures(res, out, protocols, METHODS, a, rob):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                   # pragma: no cover
        print(f"figures skipped: {e}")
        return
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2})

    # 1. accuracy with CI, both protocols
    fig, axes = plt.subplots(1, len(protocols), figsize=(6.2 * len(protocols), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, proto in zip(axes, protocols):
        rows = res["protocols"][proto]["methods"]
        x = np.arange(len(rows))
        vals = [r["top1"] * 100 for r in rows]
        err = np.array([[r["top1"] * 100 - r["ci"][0] * 100, r["ci"][1] * 100 - r["top1"] * 100] for r in rows]).T
        cols = [BASE] + [C1] * (len(rows) - 1)
        ax.bar(x, vals, 0.62, color=cols, edgecolor="white", linewidth=2)
        ax.errorbar(x, vals, yerr=err, fmt="none", ecolor=INK2, elinewidth=1.2, capsize=3)
        for xi, v, e_ in zip(x, vals, err[1]):
            ax.text(xi, v + e_ + 1.5, f"{v:.1f}", ha="center", fontsize=9, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([r["name"].split("  ")[0].replace(" (detector boxes)", "").replace("Header strip only", "Header")
                            for r in rows], fontsize=8.5)
        ax.set_title(f"{res['protocols'][proto]['refs_per_brand']} reference pages per brand", fontsize=10, color=INK)
        ax.set_ylim(0, 105)
        _style(ax)
    axes[0].set_ylabel("Top-1 brand accuracy (%)")
    fig.suptitle("Brand identification on leakage-free Phishpedia (bars: 95% CI)", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "fig_accuracy.png", dpi=170)
    plt.close(fig)

    # 2. robustness
    if rob:
        names = list(rob)
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        wd = 0.8 / len(names)
        palette = {names[0]: BASE}
        for n_, c_ in zip(names[1:], [C2, C3, C1]):
            palette[n_] = c_
        for j, n_ in enumerate(names):
            ax.bar(np.arange(len(VARIANTS)) + j * wd - 0.4 + wd / 2, [rob[n_][v] * 100 for v in VARIANTS], wd * 0.92,
                   color=palette[n_], label=n_.split("  ")[0], edgecolor="white", linewidth=1.5)
        ax.set_xticks(np.arange(len(VARIANTS)))
        ax.set_xticklabels([v.replace("_", " ") for v in VARIANTS])
        ax.set_ylabel("Top-1 (%)")
        ax.set_ylim(0, 105)
        ax.legend(frameon=False, fontsize=8.5, ncol=len(names), loc="upper center", bbox_to_anchor=(0.5, 1.13))
        _style(ax)
        fig.tight_layout()
        fig.savefig(out / "fig_robustness.png", dpi=170)
        plt.close(fig)

    # 3. accuracy vs coverage
    sel = res["protocols"]["main"]["selective"]
    if sel:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for name, s in sel.items():
            ct, kt = np.array(s["curve"][0]), np.array(s["curve"][1])
            o = np.argsort(-ct)
            acc = np.cumsum(kt[o]) / np.arange(1, len(o) + 1)
            cov = np.arange(1, len(o) + 1) / len(o)
            ax.plot(cov * 100, acc * 100, lw=2, color=BASE if name.startswith("W0") else C1, label=name.split("  ")[0])
        ax.set_xlabel("Pages answered (%)  - the rest are flagged 'unsure'")
        ax.set_ylabel("Accuracy on answered pages (%)")
        ax.set_ylim(0, 102)
        ax.legend(frameon=False)
        _style(ax)
        fig.tight_layout()
        fig.savefig(out / "fig_accuracy_vs_coverage.png", dpi=170)
        plt.close(fig)


def draw_gallery(g, cache, out, n=8):
    bank, known, te, pr, r = g
    order = [i for i in range(len(te)) if r[i] == 0][:6] + [i for i in range(len(te)) if r[i] != 0][:2]
    rows = []
    for i in order:
        yb, p, e = te[i]
        m = bank.best_logo_match(e, int(pr[i]))
        rgb, boxes = read_page(p, boxes=True, max_logos=3)
        if rgb is None:
            continue
        page = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        q = ref = None
        if m and e["boxes"]:
            k, rp, rk, cs = m
            x1, y1, x2, y2 = e["boxes"][k]
            q = cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_RGB2BGR)
            cv2.rectangle(page, (x1, y1), (x2, y2), (40, 160, 40), 5)
            rr, rbx = read_page(rp, boxes=True, max_logos=3)
            if rr is not None:
                rbx = rbx or logo_candidates(rr)[:1]
            if rr is not None and rk < len(rbx):
                a1, b1, a2, b2 = rbx[rk]
                ref = cv2.cvtColor(rr[b1:b2, a1:a2], cv2.COLOR_RGB2BGR)
        tile = np.full((200, 1000, 3), 255, np.uint8)
        tile[10:190, 10:250] = cv2.resize(page, (240, 180))
        for img, x0 in ((q, 270), (ref, 520)):
            if img is not None and img.size:
                tile[30:170, x0:x0 + 220] = _fit(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (220, 140), "logo")[..., ::-1]
        ok = r[i] == 0
        cv2.putText(tile, "page", (12, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 100), 1)
        cv2.putText(tile, "detected logo", (270, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
        cv2.putText(tile, "closest reference logo", (520, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
        cv2.putText(tile, f"true: {known[yb]}"[:34], (760, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 1)
        cv2.putText(tile, f"pred: {known[int(pr[i])]}"[:34], (760, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (40, 140, 40) if ok else (60, 70, 230), 2)
        if m:
            cv2.putText(tile, f"logo cosine {m[3]:.2f}", (760, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
        rows.append(tile)
    if rows:
        cv2.imencode(".png", np.vstack(rows))[1].tofile(str(out / "fig_examples.png"))


if __name__ == "__main__":
    main()