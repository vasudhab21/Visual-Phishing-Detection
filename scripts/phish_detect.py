#!/usr/bin/env python3
"""
Phishing vs real website: end-to-end detector and evaluation.

    python scripts/phish_detect.py --out artifacts/detect

Why the earlier pipeline could not tell phishing from real
  The Phishpedia corpus contains only phishing pages, so every earlier model learned
  "which brand does this phishing page imitate" and never saw a real website. This script
  adds two classes of REAL pages captured live (scripts/capture_references.py):
    * real brand pages (data/references)   - the hard negatives: a real PayPal login page
                                             looks exactly like a PayPal phishing page
    * ordinary popular sites (data/benign) - Tranco top sites that are not target brands

How a page is judged (Phishpedia-style identity check + learned scorer)
  1. Visual brand identification: DINOv2 vectors of the page, header strip and logo crops
     are matched against a reference bank holding real brand pages AND known phishing kits
     of each brand. -> predicted brand b*, similarity and margin.
  2. Identity check: is the page served from a domain that belongs to b*?
     (data/brand_domains.csv). Looking like PayPal while not being on paypal.com is the
     defining property of brand phishing.
  3. Text claim: does the page's own HTML name a target brand whose domains do not
     include the serving host?
  4. Credential request: does the page ask for a password?
  A gradient-boosted classifier combines these signals; it is trained and tuned on
  training pages only and scored once on held-out pages.

Evaluation hygiene
  * phishing duplicate groups never span bank / train / test;
  * an ordinary site is wholly in train or test;
  * a real brand page is never in the bank when it is scored (login vs home kept apart),
    and real-brand pages used for training and testing come from different brands;
  * URL text features (length, path, digits) are NOT used: the phishing URLs are from
    2019 feeds and the real ones are homepages, so URL shape would be a dataset artifact,
    not a phishing signal.
"""

import argparse
import ast
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from rp_fast import Bank, Cache, Dino, fuse  # noqa: E402

# words that are brand names but also everyday words: too noisy as a text claim
COMMON = {"orange", "discover", "spectrum", "free", "apple", "steam", "chase", "target",
          "spotify", "google", "amazon", "yahoo", "outlook", "office", "instagram", "facebook",
          "linkedin", "whatsapp", "netflix", "dropbox", "adobe", "ebay", "alibaba", "daum",
          "blockchain", "giffgaff", "juno", "made", "china", "ionos"}
STRONG_KW = {  # brand -> phrases that, written on a page, claim that brand
    "PayPal Inc.": ["paypal"], "Chase Personal Banking": ["chase bank", "chase online", "jpmorgan"],
    "Bank of America": ["bank of america", "bankofamerica"], "Wells Fargo & Company": ["wells fargo", "wellsfargo"],
    "Office365": ["office 365", "office365", "microsoft 365"], "Outlook": ["outlook web", "outlook.com", "hotmail"],
    "Microsoft OneDrive": ["onedrive"], "Netflix Inc.": ["netflix"], "DHL Airways, Inc.": ["dhl"],
    "Amazon.com Inc.": ["amazon.com", "amazon account"], "Adobe Inc.": ["adobe"], "AT&T Inc.": ["at&t", "att.net"],
    "Itau Unibanco S.A": ["itaú", "itau"], "Dropbox, Inc.": ["dropbox"], "Apple Inc.": ["apple id", "icloud"],
    "eBay Inc.": ["ebay"], "LinkedIn Corporation": ["linkedin"], "Yahoo! Inc": ["yahoo"],
    "Google Inc.": ["google account", "gmail"], "WeTransfer": ["wetransfer"], "DocuSign": ["docusign"],
    "1&1 Ionos": ["1&1", "1und1", "ionos"], "Scotiabank": ["scotiabank"], "Desjardins": ["desjardins"],
    "Comcast Corporation": ["xfinity", "comcast"], "DGI (French Tax Authority)": ["impots.gouv", "impôts"],
    "Grupo Santander": ["santander"], "Canadian Imperial Bank of Commerce": ["cibc"], "Bank of Montreal": ["bmo"],
    "Banco do Brasil S.A.": ["banco do brasil"], "American Express": ["american express", "amex"],
    "Credit Agricole S.A.": ["crédit agricole", "credit agricole"], "SunTrust Bank": ["suntrust"],
    "Rabobank Nederland": ["rabobank"], "RBC Royal Bank": ["royal bank", "rbc"], "IRS": ["internal revenue service"],
    "U.S. Bank": ["u.s. bank", "usbank"], "Absa Group": ["absa"], "RuneScape": ["runescape", "jagex"],
    "Chronopost International": ["chronopost"], "M & T Bank Coporation": ["m&t bank"], "Sparkasse Bank": ["sparkasse"],
    "French Health Insurance": ["ameli"], "Societe Generale": ["société générale", "societe generale"],
    "Navy Federal Credit Union": ["navy federal"], "PostFinance": ["postfinance"], "TD Bank Group": ["td bank"],
    "HSBC Bank": ["hsbc"], "La Banque postale": ["banque postale"], "Westpac Institutional Banking": ["westpac"],
    "Magalu": ["magalu", "magazine luiza"], "Steam": ["steam community", "steampowered"],
    "Instagram": ["instagram"], "Facebook, Inc.": ["facebook"], "WhatsApp": ["whatsapp"],
    "Alibaba": ["alibaba"], "Orange": ["orange.fr", "messagerie orange"], "AOL Inc.": ["aol mail"],
    "Blockchain": ["blockchain wallet", "blockchain.com"], "Spotify": ["spotify"],
}
STRONG_KW.update({  # brands that had no keyword at all
    "ASB Bank Limited": ["asb bank", "asb.co.nz"], "BT Group plc": ["bt.com", "bt broadband", "british telecom", "my bt"],
    "Daum": ["daum"], "Deutsche Telekom": ["telekom"], "Discover": ["discover card", "discover.com"],
    "Free (ISP)": ["free.fr", "freebox", "espace abonné"], "Giffgaff": ["giffgaff"],
    "ING": ["mijn ing", "ing bank", "ing.nl", "ing.de"], "Juno Online Services": ["juno.com", "juno email"],
    "Made-In-China": ["made-in-china"], "NetEase": ["netease", "163.com", "126.com"],
    "Spectrum": ["spectrum.net", "charter spectrum"], "Americanas.com S,A Comercio Electrnico": ["americanas"],
})
# the same brand filed under two labels (filesystem-sanitised name) -> one class
CANON = {"Americanas.com S_A Comercio Electrnico": "Americanas.com S,A Comercio Electrnico"}

MODE_FEATS = {  # columns usable when only some inputs exist at scoring time
    "screenshot": ["sim_fused", "margin", "logo_cos", "page_cos", "header_cos", "text_pred", "ocr_login",
                   "ocr_len", "visual_phish_score", "text_phish_score"],
    "url": ["sim_fused", "margin", "logo_cos", "page_cos", "header_cos", "dom_match", "dom_known", "text_pred",
            "ocr_login", "ocr_len", "visual_phish_score", "text_phish_score"],
}
FEATS = ["sim_fused", "margin", "logo_cos", "page_cos", "header_cos", "dom_match", "dom_known",
         "claim_offdomain", "claim_ondomain", "has_password", "n_inputs", "text_agrees",
         "text_pred", "links_brand_offhost", "ocr_login", "ocr_len", "visual_phish_score",
         "text_phish_score"]


def emb_vec(e):
    """page + header + mean of usable logo vectors -> one vector per page"""
    d = len(e["page"])
    lg = e["logos"][e["valid"]] if len(e["logos"]) else np.zeros((0, d))
    lm = lg.astype(np.float32).mean(0) if len(lg) else np.zeros(d, np.float32)
    return np.concatenate([e["page"], e["header"], lm]).astype(np.float32)


# --------------------------------------------------------------------------- helpers
def load_domains(path):
    m = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.reader(l for l in fh if not l.startswith("#")):
            if len(row) >= 3 and row[0] not in CANON:
                m[row[0]] = [d.strip().lower() for d in row[2].split(";") if d.strip()]
    return m


def on_domain(host, doms):
    host = (host or "").lower().split(":")[0]
    return any(host == d or host.endswith("." + d) for d in doms)


def read_info(d):
    try:
        return ast.literal_eval((d / "info.txt").read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}


TAG = re.compile(r"<script.*?</script>|<style.*?</style>|<[^>]+>", re.S | re.I)


def html_feats(d, cache={}):
    if d in cache:
        return cache[d]
    try:
        raw = (d / "html.txt").read_bytes()[:400_000].decode("utf-8", "replace")
    except OSError:
        raw = ""
    low = raw.lower()
    title = re.search(r"<title[^>]*>(.*?)</title>", low, re.S)
    text = (title.group(1) if title else "") + " " + TAG.sub(" ", low)[:60_000]
    text = re.sub(r"\s+", " ", text)
    pw = bool(re.search(r"type\s*=\s*[\"']?password", low))
    n_in = len(re.findall(r"<input\b", low))
    cache[d] = (text, pw, min(n_in, 30))
    _raw[d] = (low, title.group(1) if title else "")
    return cache[d]


_raw = {}   # sample dir -> (lower-cased raw html, title)


def claims(text, domains_of):
    out = set()
    for b, kws in STRONG_KW.items():
        if b in domains_of and any(k in text for k in kws):
            out.add(b)
    return out


def links_domain(d, doms):
    """the raw HTML references one of these domains (kits hot-link logos / CSS / redirects from
    the real brand site, so this catches image-only pages whose visible text names nothing)"""
    html_feats(d)
    raw = _raw[d][0]
    return any(re.search(r"[/.\"']" + re.escape(dm) + r"\b", raw) for dm in doms)


def text_scores(rows, known, domains_of):
    """(n, B) graded text evidence: brand phrase in visible text +1, in <title> +0.5,
    a link to the brand's own domain in the HTML +0.5"""
    C = np.zeros((len(rows), len(known)), np.float32)
    for i, r in enumerate(rows):
        d = Path(r["path"]).parent
        text, _, _ = html_feats(d)
        title = _raw[d][1]
        for j, b in enumerate(known):
            kw = STRONG_KW.get(b, [])
            C[i, j] = (any(k in text for k in kw) + 0.5 * any(k in title for k in kw)
                       + 0.5 * links_domain(d, domains_of.get(b, [])))
    return C


def usable(path):
    """skip blank / error screenshots (bot walls are kept: they are real pages people see)"""
    import cv2
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    return im is not None and im.std() > 6 and im.shape[0] > 100


# --------------------------------------------------------------------------- data
def load_all(a, domains_of):
    phish = defaultdict(lambda: defaultdict(list))        # brand -> group -> [rows]
    with open(a.manifest, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            r["brand"] = CANON.get(r["brand"], r["brand"])
            phish[r["brand"]][r["group"] or r["id"]].append(r)
    reals = defaultdict(lambda: defaultdict(list))        # brand -> page_kind -> [rows]
    for d in sorted(Path(a.refs).glob("*/")):
        inf = read_info(d)
        if "brand" in inf:
            inf["brand"] = CANON.get(inf["brand"], inf["brand"])
        p = d / "shot.png"
        if inf.get("brand") in domains_of and p.is_file() and usable(p):
            reals[inf["brand"]][inf.get("page_kind", "home")].append(
                {"path": str(p), "host": inf.get("host", ""), "brand": inf["brand"], "dir": d})
    benign = defaultdict(list)                            # site -> [rows]
    for d in sorted(x for bdir in (a.benign if isinstance(a.benign, list) else [a.benign])
                    for x in Path(bdir).glob("*/*/")):
        inf = read_info(d)
        p = d / "shot.png"
        if p.is_file() and usable(p):
            benign[inf.get("brand") or d.name.split("+")[0]].append(
                {"path": str(p), "host": inf.get("host", ""), "brand": None, "dir": d})
    return phish, reals, benign


# --------------------------------------------------------------------------- features
def featurize(rows, ch, S, known, domains_of, T=None, ocr=None):
    """rows / bank channels ch / brand score matrix S (n, B) -> feature matrix, predicted brand"""
    S = np.nan_to_num(S, nan=-9)
    pred = S.argmax(1)
    srt = np.sort(S, 1)
    X = []
    for i, r in enumerate(rows):
        b = pred[i]
        bname = known[b]
        g = lambda c: float(np.nan_to_num(ch[c][i, b], nan=0.0))
        text, pw, n_in = html_feats(Path(r["path"]).parent)
        cl = claims(text, domains_of)
        host = r["host"]
        dm = on_domain(host, domains_of.get(bname, []))
        off = any(not on_domain(host, domains_of[c]) for c in cl)
        on = any(on_domain(host, domains_of[c]) for c in cl)
        known_host = any(on_domain(host, ds) for ds in domains_of.values())
        X.append([srt[i, -1], srt[i, -1] - srt[i, -2], g("logo_max"), g("page"), g("header"),
                  float(dm), float(known_host), float(off), float(on), float(pw), float(n_in),
                  float(bname in cl), float(T[i, b]) if T is not None else 0.0,
                  float(links_domain(Path(r["path"]).parent, domains_of.get(bname, [])) and not dm)]
                 + ocr_feats(ocr[i] if ocr is not None else ""))
    return np.array(X, np.float32), pred


# --------------------------------------------------------------------------- on-screen text (OCR)
LOGIN_WORDS = re.compile(r"password|passwort|mot de passe|senha|contraseña|wachtwoord|sign in|log in|login|"
                         r"connexion|anmelden|entrar|iniciar sesi|verify|verif|confirm|suspend|unlock|update your")


def ocr_brand_scores(texts, known):
    """(n, B): 1 when the brand's phrase is visible on screen"""
    C = np.zeros((len(texts), len(known)), np.float32)
    for i, t in enumerate(texts):
        for j, b in enumerate(known):
            if any(k in t for k in STRONG_KW.get(b, [])):
                C[i, j] = 1.0
    return C


def ocr_feats(t):
    return [float(len(LOGIN_WORDS.findall(t))), float(min(len(t.split()), 400))]


def make_text_lr(C=1.0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True),
                         LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))


# --------------------------------------------------------------------------- brand probe
def fit_probe(embs, labels, C=0.5):
    """linear classifier over the bank's page+header+logo vectors"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Xb = np.stack([emb_vec(e) for e in embs])
    sc = StandardScaler().fit(Xb)
    return sc, LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Xb), np.asarray(labels))


def apply_probe(pm, embs, B):
    sc, lr = pm
    P = np.full((len(embs), B), -30.0, np.float32)
    P[:, lr.classes_] = np.log(np.clip(lr.predict_proba(sc.transform(np.stack([emb_vec(e) for e in embs]))),
                                       1e-12, 1))
    return P


# --------------------------------------------------------------------------- metrics
def rates(y, p):
    tp = int(((p == 1) & (y == 1)).sum()); fp = int(((p == 1) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum()); tn = int(((p == 0) & (y == 0)).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return {"accuracy": (tp + tn) / max(len(y), 1), "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-9), "fpr": fp / max(fp + tn, 1),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def acc_threshold(s, y, n_boot=60, seed=0):
    """threshold with the best training (out-of-fold) accuracy, bootstrap-median for stability"""
    rs = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        i = rs.integers(0, len(s), len(s))
        ss, yy = s[i], y[i]
        c = np.unique(ss)
        acc = [((ss > t) == yy).mean() for t in c]
        out.append(float(c[int(np.argmax(acc))]))
    return float(np.median(out))


def stable_threshold(s, y, max_fpr, n_boot=60, seed=0):
    """median of best_threshold over bootstrap resamples: with ~100-200 real training pages a 2%
    budget hinges on 2-4 pages, and a single estimate swings wildly between splits"""
    rs = np.random.default_rng(seed)
    ts = [best_threshold(s[i], y[i], max_fpr) for i in (rs.integers(0, len(s), len(s)) for _ in range(n_boot))]
    return float(np.median(ts))


def best_threshold(s, y, max_fpr):
    """highest-recall threshold whose training false-alarm rate is <= max_fpr when there are
    enough real pages to measure that (>= 100); otherwise the balanced-accuracy optimum"""
    cands = np.unique(s)
    neg, pos = s[y == 0], s[y == 1]
    best, key = 0.5, None
    for t in cands:
        fpr, tpr = (neg > t).mean() if len(neg) else 0, (pos > t).mean() if len(pos) else 0
        k = (fpr <= max_fpr, tpr) if len(neg) >= 100 else (True, tpr - fpr)
        if key is None or k > key:
            best, key = float(t), k
    return best


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/phishpedia_clean/manifest_mac.csv")
    ap.add_argument("--refs", default="data/references")
    ap.add_argument("--benign", nargs="+", default=["data/benign", "data/benign2"])
    ap.add_argument("--no-ocr", action="store_true", help="skip the on-screen text channel")
    ap.add_argument("--domains", default="data/brand_domains.csv")
    ap.add_argument("--out", default="artifacts/detect")
    ap.add_argument("--arch", default="vits14")
    ap.add_argument("--logos", type=int, default=3)
    ap.add_argument("--ref", type=int, default=20, help="phishing reference groups per brand in the bank")
    ap.add_argument("--q", type=int, default=12, help="phishing query groups per brand (split train/test)")
    ap.add_argument("--unk-q", type=int, default=3, help="query groups per non-target brand (unknown-brand phish)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--max-fpr", type=float, default=0.02, help="operating point chosen on training data")
    ap.add_argument("--brand-id", choices=["combined", "fixed"], default="combined",
                    help="combined = kNN (weights tuned on training phish) + linear probe + HTML text "
                         "(86.5%% top-1 in brand_id_bench); fixed = old fixed-weight kNN (74.8%%)")
    ap.add_argument("--mode", choices=["full", "url", "screenshot"], default="full",
                    help="inputs available at scoring time: screenshot only / screenshot + URL / "
                         "screenshot + URL + HTML")
    ap.add_argument("--view", choices=["clean", "upload"], default=None,
                    help="how query screenshots are cut up: clean = stored logo boxes, upload = "
                         "heuristic logo finding as for a user upload (default: upload unless --mode full)")
    ap.add_argument("--save-model", default="",
                    help="after evaluating, refit on ALL pages (same pipeline) and pickle a bundle here")
    ap.add_argument("--vis-C", type=float, default=0.05, help="regularisation of the visual scorer")
    ap.add_argument("--vis-aug", action="store_true",
                    help="also train the visual scorer on the stored-box view of every training page")
    ap.add_argument("--vis-extra", type=int, default=10,
                    help="spare phishing groups per brand (never queried) added as extra training "
                         "positives for the visual phish-vs-real scorer; 0 = old behaviour")
    ap.add_argument("--benign-per-site", type=int, default=0,
                    help="pages used per ordinary site (0 = all captured; old behaviour = 1)")
    a = ap.parse_args()
    qv = a.view or ("clean" if a.mode == "full" else "upload")
    fnames = [f for f in FEATS if a.mode == "full" or f in MODE_FEATS[a.mode]]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict

    domains_of = load_domains(a.domains)
    phish, reals, benign = load_all(a, domains_of)
    known = sorted(b for b in domains_of if b in phish and len(phish[b]) >= 4)
    print(f"phishing: {sum(len(g) for g in phish.values())} distinct pages / {len(phish)} brands; "
          f"target brands with domains: {len(known)}; real brand pages: "
          f"{sum(len(v) for k in reals.values() for v in k.values())} ({len(reals)} brands); "
          f"ordinary sites: {len(benign)} ({sum(len(v) for v in benign.values())} pages)", flush=True)

    cache = Cache(ROOT / "cache" / f"fast_dinov2_{a.arch}.pkl", Dino(a.arch), a.logos)
    w = {"logo_centred": 0.4, "page": 0.3, "header": 0.3}
    pooled = defaultdict(list)
    per_seed, imp = [], []
    brand_acc = []

    for seed, final in [(s_, False) for s_ in a.seeds] + ([(a.seeds[0], True)] if a.save_model else []):
        rng = random.Random(seed)
        bank_rows, q_phish, q_unk, spare = [], [], [], []
        for b in sorted(phish):
            gs = sorted(phish[b].values(), key=lambda m: m[0]["path"])
            rng.shuffle(gs)
            reps = [sorted(m, key=lambda r: r["path"])[0] for m in gs]
            if b in known:
                nq = min(a.q, len(reps) // 2)
                q_phish += [dict(r, kind="phish") for r in reps[:nq]]
                bank_rows += [dict(r, bi=known.index(b)) for r in reps[nq:nq + a.ref]]
                spare += [dict(r, kind="phish") for r in reps[nq + a.ref:nq + a.ref + a.vis_extra]]
            else:
                q_unk += [dict(r, kind="phish_unknown_brand") for r in reps[:a.unk_q]]
                spare += [dict(r, kind="phish_unknown_brand")
                          for r in reps[a.unk_q:a.unk_q + a.vis_extra]]
        # real brand pages: one page kind in the bank, the other one scored
        q_real = []
        for b, kinds in reals.items():
            if b not in known:
                continue
            ks = sorted(kinds)
            rng.shuffle(ks)
            if len(ks) == 1:
                bank_rows += [dict(r, bi=known.index(b)) for r in kinds[ks[0]]]
                continue
            bank_rows += [dict(r, bi=known.index(b)) for r in kinds[ks[0]]]
            q_real += [dict(r, kind="real_brand") for r in kinds[ks[1]][:2]]
        sites = sorted(benign)
        rng.shuffle(sites)
        nb = a.benign_per_site or None
        q_ben = [dict(r, kind="real_other", site=s) for s in sites for r in benign[s][:nb]]

        cache.fill([(r["path"], "clean") for r in bank_rows + q_phish + q_unk + q_real + q_ben + spare],
                   "page views")
        if qv != "clean":
            cache.fill([(r["path"], qv) for r in q_phish + q_unk + q_real + q_ben + spare]
                       + [(r["path"], qv) for r in bank_rows if "dir" in r], f"{qv} views")
        bank_rows = [r for r in bank_rows if cache.get(r["path"], "clean") is not None]
        from phish_ocr import OcrCache
        oc = OcrCache()
        if not a.no_ocr:
            oc.fill([r["path"] for r in q_phish + q_unk + q_real + q_ben + spare + bank_rows])
        bank = Bank(known, [(r["bi"], r["path"], cache.get(r["path"], "clean")) for r in bank_rows])

        allq = q_phish + q_unk + q_real + q_ben
        rows = [r for r in allq if cache.get(r["path"], qv) is not None]
        es = [cache.get(r["path"], qv) for r in rows]
        y = np.array([0 if r["kind"].startswith("real") else 1 for r in rows])
        kind = np.array([r["kind"] for r in rows])
        tb = np.array([known.index(r["brand"]) if r["brand"] in known else -1 for r in rows])

        # split: phish by brand-stratified halves (groups are already disjoint), real brand pages
        # by brand, ordinary sites by site (all pages of one site land on the same side)
        def part(r):
            if final:                       # deployment refit: every page is training data
                return True
            key = r.get("site") or r["brand"] or r["path"]
            if r["kind"] == "phish":
                key = r["path"]
            return random.Random(f"{seed}|{key}").random() < 0.5
        tr = np.array([part(r) for r in rows])
        te = ~tr

        # brand identification. "combined" tunes its weights on TRAINING target-brand phish only
        ch = bank.score(es)
        otx = ["" if a.no_ocr else oc.get(r["path"]) for r in rows]
        T = ocr_brand_scores(otx, known)
        if a.mode == "full":
            T = T + text_scores(rows, known, domains_of)
        if a.brand_id == "fixed":
            S = fuse(ch, w)
        else:
            from brand_id_bench import combine, probe_scores, tune_mix
            from rp_fast import tune
            cal = tr & (kind == "phish")
            chc = {k: v[cal] for k, v in ch.items()}
            w_t = tune(chc, tb[cal], ["logo", "page", "header"])
            pm = fit_probe([cache.get(r["path"], "clean") for r in bank_rows], [r["bi"] for r in bank_rows])
            parts = {"knn": fuse(ch, w_t), "probe": apply_probe(pm, es, len(known)),
                     "text": T}
            w_mix = tune_mix({k: v[cal] for k, v in parts.items()}, tb[cal])
            S = combine(parts, w_mix)
            print(f"  brand-id weights: knn {w_t}  mix {w_mix}", flush=True)
        X, pred = featurize(rows, ch, S, known, domains_of, T, otx)

        # brand identification accuracy on held-out phishing of target brands
        mk = (kind == "phish") & te
        if not final:
            brand_acc.append(float((pred[mk] == tb[mk]).mean()))

        # visual phish-vs-real prior: logistic regression on the page / header / logo vectors,
        # trained on training pages only; out-of-fold scores feed the training rows
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        E = np.stack([emb_vec(cache.get(r["path"], qv)) for r in rows])
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=a.vis_C, max_iter=3000,
                                                                class_weight="balanced"))
        vis = np.zeros(len(rows), np.float32)
        # extra training pages that are never scored: spare phishing groups (unknown brands only
        # when that brand sits on the training side) and the bank's real pages of training-side
        # brands. They join every training fold, never the held-out fold.
        ex = [r for r in spare if cache.get(r["path"], qv) is not None
              and (r["kind"] == "phish" or part(r))]
        ex += [r for r in bank_rows if "dir" in r and part(dict(r, kind="real_brand"))
               and cache.get(r["path"], qv) is not None]
        Ex = (np.stack([emb_vec(cache.get(r["path"], qv)) for r in ex]) if ex
              else np.zeros((0, E.shape[1]), np.float32))
        yx = np.array([0 if "dir" in r else 1 for r in ex], int)
        if a.vis_aug and qv != "clean":        # second view of the extra pages
            okc = [i for i, r in enumerate(ex) if cache.get(r["path"], "clean") is not None]
            Ex = np.vstack([Ex] + [emb_vec(cache.get(ex[i]["path"], "clean"))[None] for i in okc])
            yx = np.concatenate([yx, yx[okc]])
        E2 = (np.stack([emb_vec(cache.get(r["path"], "clean") or cache.get(r["path"], qv)) for r in rows])
              if a.vis_aug and qv != "clean" else None)
        idx = np.where(tr)[0]
        folds = np.array([random.Random(f"f{seed}|{i}").randrange(5) for i in idx])
        for f in range(5):
            fit, held = idx[folds != f], idx[folds == f]
            Ef, yf = (np.vstack([E[fit], E2[fit]]), np.concatenate([y[fit], y[fit]])) if E2 is not None \
                else (E[fit], y[fit])
            lr.fit(np.vstack([Ef, Ex]), np.concatenate([yf, yx]))
            vis[held] = lr.predict_proba(E[held])[:, 1]
        Ef, yf = (np.vstack([E[tr], E2[tr]]), np.concatenate([y[tr], y[tr]])) if E2 is not None \
            else (E[tr], y[tr])
        lr.fit(np.vstack([Ef, Ex]), np.concatenate([yf, yx]))
        if te.any():
            vis[te] = lr.predict_proba(E[te])[:, 1]
        print(f"  visual scorer: {int(tr.sum())} training pages + {len(ex)} extra "
              f"({int((yx == 0).sum())} real)", flush=True)
        # wording scorer: TF-IDF over the on-screen text (+ visible HTML text in full mode)
        def doc(r):
            t = "" if a.no_ocr else oc.get(r["path"])
            if a.mode == "full":
                t += " " + html_feats(Path(r["path"]).parent)[0][:20000]
            return t
        D = np.array([doc(r) for r in rows], dtype=object)
        Dx = np.array([doc(r) for r in ex], dtype=object)
        tlr = make_text_lr()
        tvis = np.zeros(len(rows), np.float32)
        for f in range(5):
            fit, held = idx[folds != f], idx[folds == f]
            tlr.fit(np.concatenate([D[fit], Dx]), np.concatenate([y[fit], yx[:len(Dx)]]))
            tvis[held] = tlr.predict_proba(D[held])[:, 1]
        tlr.fit(np.concatenate([D[tr], Dx]), np.concatenate([y[tr], yx[:len(Dx)]]))
        if te.any():
            tvis[te] = tlr.predict_proba(D[te])[:, 1]
        X = np.column_stack([X, vis, tvis])
        allow = (X[:, FEATS.index("dom_known")] == 1) if a.mode != "screenshot" else np.zeros(len(X), bool)
        X = X[:, [FEATS.index(f) for f in fnames]]

        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                             l2_regularization=1.0, class_weight="balanced",
                                             random_state=seed)
        oof = cross_val_predict(clf, X[tr], y[tr], cv=5, method="predict_proba")[:, 1]
        oof[allow[tr]] = 0.0
        thr = stable_threshold(oof, y[tr], a.max_fpr, seed=seed)
        clf.fit(X[tr], y[tr])
        if final:
            import pickle
            bundle = {"arch": a.arch, "logos": a.logos, "mode": a.mode, "view": qv, "known": known,
                      "domains_of": domains_of, "bank": bank, "w_knn": w_t, "w_mix": w_mix, "probe": pm,
                      "vis_lr": lr, "txt_lr": tlr, "ocr": not a.no_ocr, "clf": clf, "fnames": fnames, "feats_all": FEATS,
                      "thr_acc": acc_threshold(oof, y[tr]),
                      "thresholds": {fb: stable_threshold(oof, y[tr], fb) for fb in (0.01, 0.02, 0.05, 0.10)},
                      "n_train": int(len(rows) + len(ex)), "eval": str(out / "results.md")}
            Path(a.save_model).parent.mkdir(parents=True, exist_ok=True)
            Path(a.save_model).write_bytes(pickle.dumps(bundle))
            print(f"saved deployment bundle -> {a.save_model} ({len(rows)} pages + {len(ex)} extra)", flush=True)
            break
        s = clf.predict_proba(X[te])[:, 1]
        s[allow[te]] = 0.0
        p = (s > thr).astype(int)
        budgets = {}
        for fb in (0.01, 0.05, 0.10):
            tb_ = stable_threshold(oof, y[tr], fb, seed=seed)
            pb = (s > tb_).astype(int)
            budgets[f"{fb:.0%}"] = rates(y[te], pb)
        ta = acc_threshold(oof, y[tr], seed=seed)
        budgets["best-accuracy"] = rates(y[te], (s > ta).astype(int))

        # rule baseline (Phishpedia): visually matches a target brand strongly, not on its domain;
        # similarity threshold tuned on training pages
        sim_thr = best_threshold(X[tr, 0] * (~allow[tr]) - 99 * allow[tr], y[tr], a.max_fpr)
        rule = ((X[te, 0] > sim_thr) & ~allow[te]).astype(int)

        from sklearn.inspection import permutation_importance
        pi = permutation_importance(clf, X[te], y[te], scoring="roc_auc", n_repeats=5, random_state=seed)
        imp.append(pi.importances_mean)

        sd = {"seed": seed, "threshold": thr, "n_test": int(te.sum()),
              "model": rates(y[te], p) | {"auroc": auroc(y[te], s)},
              "rule": rates(y[te], rule), "budgets": budgets, "by_kind": {}}
        for k in ["phish", "phish_unknown_brand", "real_brand", "real_other"]:
            m = kind[te] == k
            if m.any():
                flag = float(p[m].mean())
                sd["by_kind"][k] = {"n": int(m.sum()), "flagged": flag, "rule_flagged": float(rule[m].mean())}
        per_seed.append(sd)
        for j, i in enumerate(np.where(te)[0]):
            pooled["rows"].append({"seed": seed, "kind": kind[i], "brand": rows[i]["brand"] or "",
                                   "host": rows[i]["host"], "pred_brand": known[pred[i]],
                                   "score": round(float(s[j]), 4), "flagged": int(p[j]),
                                   "rule_flagged": int(rule[j]), "path": rows[i]["path"]})
        m = sd["model"]
        print(f"seed {seed}: test {sd['n_test']}  acc {m['accuracy']:.3f}  P {m['precision']:.3f}  "
              f"R {m['recall']:.3f}  F1 {m['f1']:.3f}  FPR {m['fpr']:.3f}  AUROC {m['auroc']:.3f}  | "
              + "  ".join(f"{k}: {v['flagged']:.2f}" for k, v in sd["by_kind"].items()), flush=True)

    # ---------------------------------------------------------------- report
    avg = lambda f: float(np.mean([f(s) for s in per_seed]))
    sdv = lambda f: float(np.std([f(s) for s in per_seed]))
    res = {"settings": vars(a), "per_seed": per_seed, "brand_top1_on_phish": brand_acc,
           "feature_importance": dict(zip(fnames, np.mean(imp, 0).round(4).tolist()))}
    (out / "results.json").write_text(json.dumps(res, indent=2))
    with open(out / "predictions.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(pooled["rows"][0]))
        wr.writeheader(); wr.writerows(pooled["rows"])

    L = ["# Phishing vs real website - results", "",
         f"Inputs: {a.mode} (query view: {qv}). Seeds {a.seeds}; every number is on held-out test pages (mean ± sd over seeds). "
         f"{len(known)} target brands; operating threshold set on training data for ≤{a.max_fpr:.0%} false alarms.", "",
         "| Detector | Accuracy | Precision | Recall (phish caught) | F1 | False-alarm rate | AUROC |",
         "|---|---|---|---|---|---|---|"]
    for name, key in [("Rule: looks like brand X, not on X's domain", "rule"), ("Full model (this script)", "model")]:
        row = [f"{avg(lambda s: s[key][m]):.3f} ± {sdv(lambda s: s[key][m]):.3f}"
               for m in ["accuracy", "precision", "recall", "f1", "fpr"]]
        au = f"{avg(lambda s: s[key]['auroc']):.3f}" if key == "model" else "-"
        L.append(f"| {name} | " + " | ".join(row) + f" | {au} |")
    L += ["", "## Trade-off: false-alarm budget set on training data -> test results", "",
          "| Budget | Accuracy | Precision | Recall (phish caught) | F1 | Test false-alarm rate |",
          "|---|---|---|---|---|---|"]
    for bk in per_seed[0]["budgets"]:
        lab = bk if bk == "best-accuracy" else f"≤{bk}"
        L.append(f"| {lab} | " + " | ".join(f"{avg(lambda s: s['budgets'][bk][m]):.3f}"
                                            for m in ["accuracy", "precision", "recall", "f1", "fpr"]) + " |")
    L += ["", "## Flag rate by page type (model)", "",
          "| Page type | Test pages / seed | Flagged as phishing | Rule flagged |", "|---|---|---|---|"]
    for k, lab in [("phish", "Phishing, target brand"), ("phish_unknown_brand", "Phishing, brand not in list"),
                   ("real_brand", "Real brand site (e.g. real paypal.com)"), ("real_other", "Other real site")]:
        if all(k in s["by_kind"] for s in per_seed):
            L.append(f"| {lab} | {avg(lambda s: s['by_kind'][k]['n']):.0f} | "
                     f"{avg(lambda s: s['by_kind'][k]['flagged']):.1%} | {avg(lambda s: s['by_kind'][k]['rule_flagged']):.1%} |")
    L += ["", f"Brand identification top-1 on target-brand phishing: {np.mean(brand_acc):.1%}", "",
          "## What drives the decision (permutation importance, AUROC drop)", ""]
    L += [f"- {k}: {v:.3f}" for k, v in sorted(res["feature_importance"].items(), key=lambda t: -t[1])]
    (out / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
