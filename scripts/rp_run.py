#!/usr/bin/env python3
"""
Run the region-level architecture end to end and save the results.

  python scripts/rp_run.py --source phish360  --root D:/phish360 --encoder dinov2 --out artifacts/rp_phish360
  python scripts/rp_run.py --source manifest  --manifest data/synthetic/manifest.csv --encoder handcrafted --out artifacts/rp_smoke

Writes into --out:  results.json  results.md  predictions.csv  fig_ablation.png  heatmaps/  run_log.txt
"""

import argparse
import csv
import json
import random
import sys
import time
from collections import defaultdict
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

from regionphish import augment                                                     # noqa: E402
from regionphish.data import (load_manifest, load_phish360, load_phishpedia,        # noqa: E402
                              load_phishpedia_folder, registered_domain)
from regionphish.dedup import group_duplicates                                      # noqa: E402
from regionphish.encoders import make_encoder                                       # noqa: E402
from regionphish.features import (CHANNELS, VISUAL, VISUAL_W, BrandBank,          # noqa: E402
                                  _maxsim, channels, context, extract, ocr_tokens,
                                  set_tesseract)
from regionphish.regions import read_page                                           # noqa: E402
from regionphish.router import (Router, conformal_threshold,                        # noqa: E402
                                selective_threshold)
from visionphish import metrics as MET                                              # noqa: E402

ALL = VISUAL + [4, 5] + VISUAL_W
CONFIGS = [  # name, channel columns, router kind, trained on augmented pages?
    ("W0  global page vector (same encoder)", [6], None, None),
    ("R   regions (page+header+logo+tiles)", VISUAL, "gated", True),
    ("Rw  regions, distinctive-patch weighting", VISUAL_W, "gated", True),
    ("R+T regions + text", VISUAL + VISUAL_W + [4], "gated", True),
    ("R+T+L, linear fusion", ALL, "linear", True),
    ("FULL, no augmentation", ALL, "gated", False),
    ("FULL  gated router + augmentation", ALL, "gated", True),
]
FULL = "FULL  gated router + augmentation"
VARIANTS = ["clean"] + augment.TRAIN_FAMS + augment.HELDOUT_FAMS


def pad(P):
    return np.where(np.isfinite(P), P, -np.inf)


def _fpr(flag, y, listed, want):
    m = (y == 0) & (listed == want)
    return float(flag[m].mean()) if m.any() else None


def per_query(S, truth):
    S = pad(S)
    order = np.argsort(-S, axis=1)
    rank = np.argmax(order == truth[:, None], axis=1) + 1
    return {"c1": (rank <= 1).astype(float), "c3": (rank <= 3).astype(float),
            "c5": (rank <= 5).astype(float), "rr": 1.0 / rank}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["manifest", "folder", "phishpedia", "phish360"], required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--root", help="dataset folder (re-points paths)")
    ap.add_argument("--index", default="artifacts/index.json", help="Phishpedia index.json")
    ap.add_argument("--encoder", default="handcrafted", choices=["handcrafted", "dinov2"])
    ap.add_argument("--brands", type=int, default=24, help="evaluated (queried) brands")
    ap.add_argument("--unseen", type=int, default=6, help="brands withheld from the reference list")
    ap.add_argument("--ref-only", type=int, default=0, help="extra reference-only brands")
    ap.add_argument("--ref", type=int, default=8, help="reference pages per brand")
    ap.add_argument("--q-train", type=int, default=8)
    ap.add_argument("--q-cal", type=int, default=6)
    ap.add_argument("--q-test", type=int, default=8)
    ap.add_argument("--n-neg", type=int, default=200, help="legitimate pages used as negatives")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--domains", default="derive", help="derive | phishpedia | path/to.json")
    ap.add_argument("--dedup-thresh", type=int, default=6, help="pHash Hamming distance for near-duplicates (0 = exact hash only)")
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--tesseract", help="path to tesseract.exe if it is not on PATH")
    ap.add_argument("--res", default="hi", choices=["hi", "lo"],
                    help="DINOv2 input size: hi keeps region shapes (sharper header/logo), lo = old 112x112")
    ap.add_argument("--logo-source", default="dataset", choices=["dataset", "heuristic"],
                    help="dataset: logo boxes from yolo_coords.txt/coords.txt next to each screenshot "
                         "(falls back to the heuristic when a page has none)")
    ap.add_argument("--logo-class", type=int, default=0, help="class id of 'logo' in the coordinate files")
    ap.add_argument("--q-train-max", type=int, default=20,
                    help="training groups per brand: all groups left after reference/calibration/test, up to this many")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--train-per-group", type=int, default=3,
                    help="members of each training duplicate group used for training (weighted 1/n); 1 = one page per group")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    (out / "heatmaps").mkdir(parents=True, exist_ok=True)
    LOG = []

    def log(m=""):
        print(m, flush=True)
        LOG.append(str(m))

    log("=" * 78)
    log("Region-level phishing brand identification — run")
    log("=" * 78)

    # ------------------------------------------------------------------ data
    pre_groups = {}
    if a.source == "manifest":
        recs = load_manifest(a.manifest, a.root)
        with open(a.manifest, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("group"):
                    pre_groups[row["id"]] = row["group"]          # from scripts/rp_clean.py
    elif a.source == "folder":
        recs = load_phishpedia_folder(a.root)
    elif a.source == "phishpedia":
        recs = load_phishpedia(a.index, a.root)
    else:
        recs = load_phish360(a.root)
    recs = [r for r in recs if Path(r.path).is_file()]
    n_phish = sum(r.label == "phish" for r in recs)
    n_legit = sum(r.label == "legit" for r in recs)
    log(f"records with a readable file: {len(recs)}  (phish {n_phish}, legit {n_legit})")
    if not any(r.brand and r.label == "phish" for r in recs):
        sys.exit("no brand labels found — brand identification cannot be evaluated on this data. "
                 "Run scripts/rp_prepare.py and check the brand field.")
    t0 = time.perf_counter()
    lab = [r for r in recs if r.brand or r.label == "legit"]
    if pre_groups and all(r.id in pre_groups for r in lab):
        groups = {r.id: pre_groups[r.id] for r in lab}
        log("duplicate groups: taken from the cleaned manifest (scripts/rp_clean.py)")
    else:
        groups = group_duplicates(lab, a.dedup_thresh)
    log(f"dedup: {len(groups)} labelled pages -> {len(set(groups.values()))} distinct renderings "
        f"({100*(1-len(set(groups.values()))/max(1,len(groups))):.1f}% duplicates, {time.perf_counter()-t0:.0f}s)")

    # brand -> registered domains (for the domain-consistency step)
    if a.domains == "phishpedia":
        sys.path.insert(0, str(ROOT / "scripts"))
        from run_experiment import BRAND_DOMAINS
        DOM = {b: set(v) for b, v in BRAND_DOMAINS.items()}
    elif a.domains == "derive":
        DOM = defaultdict(set)
        for r in recs:
            if r.label == "legit" and r.brand and r.host:
                DOM[r.brand].add(registered_domain(r.host))
    else:
        DOM = {b: set(v) for b, v in json.load(open(a.domains)).items()}

    enc = make_encoder(a.encoder, a.res)
    use_ocr = not a.no_ocr
    if use_ocr and not set_tesseract(a.tesseract):
        log("!! OCR requested but Tesseract was not found (install it, or pass --tesseract PATH). "
            "Continuing WITHOUT OCR; the text channel will be empty.")
        use_ocr = False
    workers = a.workers or (1 if a.encoder == "dinov2" else 2)
    use_boxes = a.logo_source == "dataset"
    ocr_cache = {}                       # (id, variant) -> words; reused across seeds
    box_seen = {"with": 0, "all": 0}

    def view(r, v, o):
        """full features of one (page, manipulation)"""
        rgb, boxes = read_page(r.path, boxes=use_boxes, logo_class=a.logo_class)
        if rgb is None:
            return None
        box_seen["all"] += 1
        box_seen["with"] += bool(boxes)
        img = augment.apply(v, rgb, boxes)
        tok = None
        if o:
            if (r.id, v) not in ocr_cache:
                ocr_cache[(r.id, v)] = ocr_tokens(img)
            tok = ocr_cache[(r.id, v)]
        return extract(img, enc, False, boxes=boxes, tokens=tok)

    def run_many(fn, todo):
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(fn, todo))

    # ------------------------------------------------------------------ seeds
    store = {c[0]: {v: defaultdict(list) for v in VARIANTS} for c in CONFIGS}
    pooled = defaultdict(list)           # abstention / detection / open-set records
    per_seed = []
    splits_log = []
    example_done = False

    for seed in a.seeds:
        log(f"\n--- seed {seed} " + "-" * 60)
        rng = random.Random(seed)

        members_of = {}

        def reps(label):
            """one representative per duplicate group; members_of keeps the whole group."""
            d = defaultdict(lambda: defaultdict(list))
            for r in recs:
                if r.label == label and (r.brand or label == "legit"):
                    d[r.brand][groups[r.id]].append(r)
            out = {}
            for b, gs in d.items():
                out[b] = []
                for g in gs.values():
                    g = list(g)
                    rng.shuffle(g)
                    members_of[g[0].id] = g
                    out[b].append(g[0])
            return out

        P, L = reps("phish"), reps("legit")
        for d in (P, L):
            for b in d:
                rng.shuffle(d[b])
        nq = a.q_train + a.q_cal + a.q_test
        ev, unseen_c, ref_only_c = [], [], []
        order = sorted(b for b in (set(P) | set(L)) if b)
        rng.shuffle(order)
        info = {}
        for b in order:
            pg, lg = P.get(b, []), L.get(b, [])
            if len(lg) >= a.ref:
                refs, qpool, kind = lg[:a.ref], pg, "legit"
            else:
                refs, qpool, kind = pg[:a.ref], pg[a.ref:], "phish"
            info[b] = (refs, qpool, kind)
        ev = [b for b in order if len(info[b][0]) >= a.ref and len(info[b][1]) >= nq][:a.brands]
        rest = [b for b in order if b not in ev]
        unseen_b = [b for b in rest if len(P.get(b, [])) >= a.q_test][:a.unseen]
        rest2 = [b for b in rest if b not in unseen_b]
        ref_only_b = [b for b in rest2 if len(info[b][0]) >= a.ref][:a.ref_only]
        if len(ev) < 2:
            sys.exit(f"only {len(ev)} brands have {a.ref} reference + {nq} query distinct pages — "
                     f"lower --ref/--q-* or use a bigger dataset. Run scripts/rp_prepare.py to see the counts.")
        log(f"brands: evaluated {len(ev)}, unseen {len(unseen_b)}, reference-only {len(ref_only_b)}; "
            f"reference list = {len(ev)+len(ref_only_b)}  (chance top-1 {1/(len(ev)+len(ref_only_b)):.3f})")
        log(f"reference pages from: " + ", ".join(sorted({info[b][2] for b in ev + ref_only_b})))

        ref_b = {b: info[b][0] for b in ev + ref_only_b}
        qtr, qcal, qte = {}, {}, {}
        ntr_max = max(a.q_train, a.q_train_max)
        for b in ev:
            q = info[b][1]                   # test and calibration first, every spare group trains
            qte[b] = q[:a.q_test]
            qcal[b] = q[a.q_test:a.q_test + a.q_cal]
            qtr[b] = q[a.q_test + a.q_cal: a.q_test + a.q_cal + ntr_max]
        # training uses EVERY member of a training group (capped), weighted 1/members, so the
        # data keeps its size while a page copied many times cannot dominate the router.
        wmap = {}
        qtr_all = {}
        for b in ev:
            qtr_all[b] = []
            for r in qtr[b]:
                ms = members_of.get(r.id, [r])[: max(1, a.train_per_group)]
                qtr_all[b] += ms
                for m in ms:
                    wmap[m.id] = 1.0 / len(ms)
        unseen_q = [r for b in unseen_b for r in P[b][: a.q_test]]
        used = {r.id for rs in ref_b.values() for r in rs}
        negs = [r for b in L for r in L[b] if r.id not in used]
        rng.shuffle(negs)
        negs = negs[: a.n_neg]
        splits_log.append({"seed": seed, "evaluated": ev, "unseen": unseen_b, "ref_only": ref_only_b,
                           "n_neg": len(negs)})

        # ---- extract: reference pages keep full features (they form the bank); every query
        # view is reduced to its channel scores straight away, so memory stays small.
        t0 = time.perf_counter()
        ref_items = list({r.id: r for rs in ref_b.values() for r in rs}.values())
        ref_feats = dict(zip([r.id for r in ref_items], run_many(lambda r: view(r, "clean", False), ref_items)))
        bank = BrandBank({b: [ref_feats[r.id] for r in rs if ref_feats.get(r.id)] for b, rs in ref_b.items()})
        del ref_feats
        brands = bank.brands
        bidx = {b: i for i, b in enumerate(brands)}

        items = []
        for b in ev:
            items += [(r, v, use_ocr) for r in qtr_all[b] for v in ["clean"] + augment.TRAIN_FAMS]
            items += [(r, "clean", use_ocr) for r in qcal[b]]
            items += [(r, v, use_ocr) for r in qte[b] for v in VARIANTS]
        items += [(r, "clean", use_ocr) for r in unseen_q + negs]
        items = list({(r.id, v, o): (r, v, o) for r, v, o in items}.values())

        def reduce(t):
            r, v, o = t
            f = view(r, v, o)
            return (r.id, v, o), (None if f is None else (channels(f, bank), context(f)))

        qcache = dict(run_many(reduce, items))
        log(f"extracted {len(ref_items)} reference pages + {len(items)} query views in {time.perf_counter()-t0:.0f}s "
            f"({(time.perf_counter()-t0)/max(1,len(items)+len(ref_items)):.2f}s each, encoder {enc.name}, "
            f"OCR {'on' if use_ocr else 'off'}, logo boxes from dataset on "
            f"{100*box_seen['with']/max(1,box_seen['all']):.0f}% of pages)")

        def F(r, v="clean", o=use_ocr):
            return qcache.get((r.id, v, o))

        def tensor(rs, v="clean"):
            keep = [r for r in rs if F(r, v)]
            if not keep:
                return keep, np.zeros((0, len(brands), len(CHANNELS)), np.float32), np.zeros((0, 3), np.float32)
            return (keep, np.stack([F(r, v)[0] for r in keep]), np.stack([F(r, v)[1] for r in keep]))

        def gather(qd, variants):
            res = {}
            for v in variants:
                rs, Cs, ctxs, tr = [], [], [], []
                for b in ev:
                    k, C, x = tensor(qd[b], v)
                    rs += k
                    Cs.append(C)
                    ctxs.append(x)
                    tr += [bidx[b]] * len(k)
                res[v] = (rs, np.concatenate(Cs), np.concatenate(ctxs), np.array(tr))
            return res

        T0 = time.perf_counter()
        TR = gather(qtr_all, ["clean"] + augment.TRAIN_FAMS)
        TRW = {v: np.array([wmap.get(r.id, 1.0) for r in TR[v][0]]) for v in TR}
        CAL = gather(qcal, ["clean"])["clean"]
        TE = gather(qte, VARIANTS)
        log(f"train queries {len(TR['clean'][0])} pages from {sum(len(qtr[b]) for b in ev)} groups | calibration {len(CAL[0])} | test {len(TE['clean'][0])} "
            f"| gathered in {time.perf_counter()-T0:.0f}s")

        # ---- fit + evaluate every configuration
        full_router = None
        for name, cols, kind, aug in CONFIGS:
            if kind is None:
                scorer = lambda C, x: np.where(np.isnan(C[:, :, 6]), -np.inf, C[:, :, 6])
            else:
                vs = ["clean"] + augment.TRAIN_FAMS if aug else ["clean"]
                Cs = np.concatenate([TR[v][1] for v in vs])
                xs = np.concatenate([TR[v][2] for v in vs])
                ts = np.concatenate([TR[v][3] for v in vs])
                ws = np.concatenate([TRW[v] for v in vs])
                R = Router(kind, cols, seed).fit(Cs, xs, ts, ws)
                scorer = R.score
                if name == FULL:
                    full_router = R
            for v in VARIANTS:
                rs, C, x, tr = TE[v]
                for k, arr in per_query(scorer(C, x), tr).items():
                    store[name][v][k].append(arr)
        log("fitted and evaluated all configurations")

        # ---- abstention, open set, detection (FULL router)
        R = full_router
        P_cal = R.score(CAL[1], CAL[2])
        tau_s = selective_threshold(P_cal, CAL[3], a.alpha)
        fallback = tau_s < 0
        tau_s = abs(tau_s)
        tau_c = conformal_threshold(P_cal, CAL[3], a.alpha)
        log(f"abstention thresholds (alpha {a.alpha}): selective {tau_s:.3f}"
            + (" (target accuracy not reachable on calibration; most precise threshold accepting >=10% used)" if fallback else "")
            + f" | conformal {tau_c:.3f}")
        for v in VARIANTS:
            rs, C, x, tr = TE[v]
            Pm = R.score(C, x)
            top, ptop = Pm.argmax(1), Pm.max(1)
            pooled[f"ptop_{v}"].append(ptop)
            pooled[f"right_{v}"].append(top == tr)
            pooled[f"accept_{v}"].append(ptop >= tau_s)
            pooled[f"cover_{v}"].append(Pm[np.arange(len(tr)), tr] >= tau_c)
            pooled[f"setsize_{v}"].append((Pm >= tau_c).sum(1))
        un_r, un_C, un_x = tensor(unseen_q)
        Pu = R.score(un_C, un_x) if len(un_r) else np.zeros((0, len(brands)))
        pooled["ptop_unseen"].append(Pu.max(1) if len(un_r) else np.array([]))
        pooled["accept_unseen"].append(Pu.max(1) >= tau_s if len(un_r) else np.array([], bool))
        pooled["setsize_unseen"].append((Pu >= tau_c).sum(1) if len(un_r) else np.array([]))

        ng_r, ng_C, ng_x = tensor(negs)
        Pn = R.score(ng_C, ng_x) if len(ng_r) else np.zeros((0, len(brands)))

        def decide(Pm, rs):
            y_s, flag = [], []
            for row, r in zip(Pm, rs):
                b = brands[int(row.argmax())]
                dset = DOM.get(b, set())
                host = registered_domain(r.host) if r.host else ""
                known = row.max() >= tau_s
                mism = True if not DOM else (bool(dset) and bool(host) and host not in dset)
                flag.append(bool(known and mism))
                y_s.append(float(row.max()) * float(mism))
            return np.array(flag), np.array(y_s)

        pos_r = TE["clean"][0] + un_r
        pos_P = np.concatenate([R.score(TE["clean"][1], TE["clean"][2]), Pu]) if len(un_r) else R.score(TE["clean"][1], TE["clean"][2])
        fp_, sp_ = decide(pos_P, pos_r)
        fn_, sn_ = decide(Pn, ng_r) if len(ng_r) else (np.array([], bool), np.array([]))
        pooled["det_listed"].append(np.r_[np.ones(len(fp_)), [r.brand in bidx for r in ng_r]].astype(bool))
        pooled["det_y"].append(np.r_[np.ones(len(fp_)), np.zeros(len(fn_))])
        pooled["det_flag"].append(np.r_[fp_, fn_])
        pooled["det_score"].append(np.r_[sp_, sn_])

        # ---- predictions + heatmaps (first seed only)
        if not example_done:
            P_clean = R.score(TE["clean"][1], TE["clean"][2])
            with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["id", "true_brand", "pred_top1", "p_top1", "pred_top3", "accepted", "correct"])
                for r, row, t in zip(TE["clean"][0], P_clean, TE["clean"][3]):
                    top3 = [brands[j] for j in np.argsort(-row)[:3]]
                    w.writerow([r.id, brands[t], top3[0], f"{row.max():.4f}", " | ".join(top3),
                                int(row.max() >= tau_s), int(brands[int(row.argmax())] == brands[t])])
            shown = 0
            for v in ["clean", "logo_removal"]:
                for r, row in list(zip(TE[v][0], R.score(TE[v][1], TE[v][2])))[:4]:
                    f = view(r, v, False)
                    pb = brands[int(row.argmax())]
                    rgb0, bx0 = read_page(r.path, boxes=use_boxes, logo_class=a.logo_class)
                    rgb = augment.apply(v, rgb0, bx0)
                    heat = np.zeros(rgb.shape[:2], np.float32)
                    for k, i, p in f["regions"]:
                        key = ("tile", i) if k == "tile" else (k, 0)
                        refp = bank.patches(key, pb)
                        if k == "page" or refp is None:
                            continue
                        box = next(bx for kk, ii, bx in f["boxes"] if kk == k and ii == i)
                        s = _maxsim(p, refp)
                        x1, y1, x2, y2 = box
                        heat[y1:y2, x1:x2] = np.maximum(heat[y1:y2, x1:x2], s)
                    heat = (heat - heat[heat > 0].min()) / (np.ptp(heat[heat > 0]) + 1e-6) if (heat > 0).any() else heat
                    cm = cv2.applyColorMap((np.clip(heat, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
                    ov = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.55, cm, 0.45, 0)
                    cv2.imwrite(str(out / "heatmaps" / f"{v}_{shown}_{pb.replace(' ', '_')}.png"), ov)
                    shown += 1
            example_done = True

        per_seed.append({"seed": seed, "n_test": int(len(TE['clean'][0])), "n_unseen": int(len(un_r)),
                         "n_neg": int(len(ng_r)), "tau_selective": tau_s, "selective_fallback": bool(fallback),
                         "tau_conformal": tau_c})

    # ------------------------------------------------------------------ aggregate
    def cat(k):
        return np.concatenate(pooled[k]) if pooled[k] else np.array([])

    res = {"config": {k: v for k, v in vars(a).items()}, "encoder": enc.name, "ocr": use_ocr,
           "dedup": {"labelled_pages": len(groups), "distinct": len(set(groups.values()))},
           "splits": splits_log, "per_seed": per_seed, "ablation": [], "robustness": {}}

    def pool(name, v, k):
        return np.concatenate(store[name][v][k])

    w0 = pool(CONFIGS[0][0], "clean", "c1")
    for name, *_ in CONFIGS:
        c1, c3, c5, rr = (pool(name, "clean", k) for k in ("c1", "c3", "c5", "rr"))
        lo, hi = MET.bootstrap_ci(c1)
        row = {"name": name, "top1": float(c1.mean()), "top1_ci95": [lo, hi], "top3": float(c3.mean()),
               "top5": float(c5.mean()), "mrr": float(rr.mean()), "n": int(len(c1))}
        if name != CONFIGS[0][0]:
            t = MET.paired_test(c1, w0)
            row.update(delta_vs_w0=t["mean_difference"], p_vs_w0=t["p_value"])
        res["ablation"].append(row)
        res["robustness"][name] = {v: float(pool(name, v, "c1").mean()) for v in VARIANTS}

    # abstention / open set
    ab = {}
    for v in VARIANTS:
        acc, right = cat(f"accept_{v}").astype(bool), cat(f"right_{v}").astype(bool)
        ab[v] = {"coverage_accepted": float(acc.mean()),
                 "selective_accuracy": float(right[acc].mean()) if acc.any() else None,
                 "conformal_set_coverage": float(cat(f"cover_{v}").mean()),
                 "mean_set_size": float(cat(f"setsize_{v}").mean())}
    pu = cat("ptop_unseen")
    os_ = {"n_unseen_queries": int(len(pu))}
    if len(pu):
        os_.update(MET.openset_metrics(cat("ptop_clean"), pu))
        os_["unseen_rejected_selective"] = float(1 - cat("accept_unseen").astype(bool).mean())
        os_["unseen_mean_conformal_set_size"] = float(cat("setsize_unseen").mean())
    res["abstention"], res["open_set"] = ab, os_

    # detection (only meaningful with both classes)
    y, flag, sc = cat("det_y"), cat("det_flag").astype(bool), cat("det_score")
    det = {"n_phish": int((y == 1).sum()), "n_legit": int((y == 0).sum())}
    if det["n_phish"] and det["n_legit"]:
        tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
        fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else float("nan")
        rec = tp / (tp + fn) if tp + fn else float("nan")
        fpr, tpr, _ = MET.roc_curve(y, sc)
        det.update(precision=prec, recall=rec, f1=2 * prec * rec / (prec + rec) if prec + rec else float("nan"),
                   false_positive_rate=fp / (fp + tn), auc=float(MET.auc(fpr, tpr)),
                   tp=tp, fp=fp, fn=fn, tn=tn,
                   fpr_listed_brands=_fpr(flag, y, cat("det_listed").astype(bool), True),
                   fpr_unlisted_brands=_fpr(flag, y, cat("det_listed").astype(bool), False),
                   note=("flag = confident brand match AND serving domain not in that brand's domain list" if DOM else
                         "NO brand domains available (legitimate pages carry no brand/URL), so flag = confident brand "
                         "imitation only; a genuine brand site would also be flagged. Treat as an imitation detector."))
    else:
        det["note"] = "no legitimate pages in this run, so detection metrics are not defined"
    res["detection"] = det
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")

    # ------------------------------------------------------------------ report
    L = ["# Region-level architecture — results", "",
         f"Encoder `{enc.name}`, OCR {'on' if use_ocr else 'off'}, logo boxes {a.logo_source}, "
         f"training groups per brand up to {max(a.q_train, a.q_train_max)} (x{a.train_per_group} members), seeds {a.seeds}, "
         f"{res['ablation'][0]['n']} pooled clean test queries, alpha {a.alpha}.", "",
         f"Dedup: {len(groups)} labelled pages -> {len(set(groups.values()))} distinct renderings; "
         "each group sits wholly on one side of every split, training uses all members of a training group "
         "(weighted 1/size), and test/calibration score one page per group.", "",
         "## Brand identification (clean test pages)", "",
         "| Configuration | Top-1 | 95% CI | Top-3 | Top-5 | MRR | Δ top-1 vs W0 | p |", "|---|---|---|---|---|---|---|---|"]
    for r in res["ablation"]:
        d = f"{r['delta_vs_w0']*100:+.1f}" if "delta_vs_w0" in r else "—"
        p = f"{r['p_vs_w0']:.3f}" if "p_vs_w0" in r else "—"
        L.append(f"| {r['name']} | {r['top1']*100:.1f} | [{r['top1_ci95'][0]*100:.1f}, {r['top1_ci95'][1]*100:.1f}] "
                 f"| {r['top3']*100:.1f} | {r['top5']*100:.1f} | {r['mrr']:.3f} | {d} | {p} |")
    L += ["", "## Robustness — top-1 per manipulation (* = family never seen in router training)", "",
          "| Configuration | " + " | ".join(v + ("*" if v in augment.HELDOUT_FAMS else "") for v in VARIANTS) + " |",
          "|---|" + "---|" * len(VARIANTS)]
    for name, *_ in CONFIGS:
        L.append(f"| {name} | " + " | ".join(f"{res['robustness'][name][v]*100:.1f}" for v in VARIANTS) + " |")
    fb = [p_["seed"] for p_ in per_seed if p_.get("selective_fallback")]
    L += ["", f"## Abstention (FULL router, alpha {a.alpha})", "",
          "Confidence = the router's score for its top brand, normalised over all brands." +
          (f" Seeds {fb}: the {100*(1-a.alpha):.0f}% accuracy target was not reachable on calibration pages, "
           "so the most precise threshold accepting at least 10% of them was used." if fb else ""), "",
          "| Variant | Accepted | Accuracy when accepted | Conformal coverage | Mean set size |", "|---|---|---|---|---|"]
    for v in VARIANTS:
        x = ab[v]
        sa = "—" if x["selective_accuracy"] is None else f"{x['selective_accuracy']*100:.1f}"
        L.append(f"| {v} | {x['coverage_accepted']*100:.1f} | {sa} | {x['conformal_set_coverage']*100:.1f} | {x['mean_set_size']:.2f} |")
    L += ["", "## Open set (brands withheld from the reference list)", ""]
    if len(pu):
        L += [f"- unseen-brand queries: {os_['n_unseen_queries']}",
              f"- AUROC known vs unseen (by top confidence): {os_['auroc']:.3f}",
              f"- unseen queries rejected by the selective rule: {os_['unseen_rejected_selective']*100:.1f}%",
              f"- mean conformal set size on unseen brands: {os_['unseen_mean_conformal_set_size']:.2f}"]
    else:
        L.append("- no unseen-brand queries in this run")
    L += ["", "## Phishing vs legitimate (domain-consistency decision)", ""]
    if "precision" in det:
        L += [f"- phishing pages {det['n_phish']}, legitimate pages {det['n_legit']}",
              f"- precision {det['precision']*100:.1f}% | recall {det['recall']*100:.1f}% | F1 {det['f1']*100:.1f}% "
              f"| false-positive rate {det['false_positive_rate']*100:.1f}% | AUC {det['auc']:.3f}",
              "- false-positive rate on legitimate pages of brands IN the reference list: "
              + ("n/a" if det["fpr_listed_brands"] is None else f"{det['fpr_listed_brands']*100:.1f}%")
              + " | of brands NOT in the list: "
              + ("n/a" if det["fpr_unlisted_brands"] is None else f"{det['fpr_unlisted_brands']*100:.1f}%"),
              f"- {det['note']}"]
    else:
        L.append(f"- {det['note']}")
    (out / "results.md").write_text("\n".join(L), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        wd = 0.8 / len(CONFIGS)
        for j, (name, *_) in enumerate(CONFIGS):
            ax.bar(np.arange(len(VARIANTS)) + j * wd, [res["robustness"][name][v] * 100 for v in VARIANTS],
                   wd, label=name.split("  ")[0].strip() if "  " in name else name)
        ax.set_xticks(np.arange(len(VARIANTS)) + 0.4)
        ax.set_xticklabels([v + ("*" if v in augment.HELDOUT_FAMS else "") for v in VARIANTS], fontsize=8)
        ax.set_ylabel("top-1 (%)")
        ax.set_ylim(0, 122)
        ax.set_title("Top-1 by configuration and manipulation (* held out from training)")
        ax.legend(fontsize=7, ncol=3)
        fig.tight_layout()
        fig.savefig(out / "fig_ablation.png", dpi=150)
    except Exception as e:                                   # pragma: no cover
        log(f"figure skipped: {e}")

    log("\n" + "\n".join(L))
    (out / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\nsaved to {out}/")


if __name__ == "__main__":
    main()