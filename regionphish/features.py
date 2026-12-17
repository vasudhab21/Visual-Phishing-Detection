"""
Steps 3a-3c — compare a page with a brand, piece by piece.

Per (query page, brand) six channels are produced; NaN means "this evidence is not
available for this page" (for example no logo found, or no readable text):

  c_page    whole first screen vs the brand's reference pages        (the old approach)
  c_header  header band
  c_logo    best logo-candidate match
  c_tiles   3x3 grid, position by position
  c_text    OCR words vs the brand name                              (works with no logo)
  c_layout  where the structure sits on the page                     (works with no logo, no text)
  c_global  ONE averaged page vector, cosine to the nearest reference page. This is the
            classic global-embedding baseline with the same encoder. It is used only by the
            baseline configuration, never by the router.
  c_*_w     the four visual channels again, but each query patch is weighted by how much it
            tells brands apart (best-brand match minus average match). Patches that look alike
            for every brand - white background, plain form fields - then count for little.

Visual channels use MaxSim: for every patch of the query region find its most similar patch
in the brand's reference bank, then average. It needs no training and every region gets its
own score, which is what makes the heatmap an actual explanation.
"""

from __future__ import annotations

import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from .regions import layout_signature, propose

CHANNELS = ["c_page", "c_header", "c_logo", "c_tiles", "c_text", "c_layout", "c_global",
            "c_page_w", "c_header_w", "c_logo_w", "c_tiles_w"]
VISUAL, VISUAL_W = [0, 1, 2, 3], [7, 8, 9, 10]


def set_tesseract(path=None):
    """Point pytesseract at tesseract.exe (Windows installs are often not on PATH).
    Returns True when OCR is usable."""
    import shutil
    try:
        import pytesseract
    except ImportError:
        return False
    cands = [path] if path else []
    cands += [shutil.which("tesseract"), r"C:\Program Files\Tesseract-OCR\tesseract.exe",
              r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"]
    for c in cands:
        if c and Path(c).is_file():
            pytesseract.pytesseract.tesseract_cmd = c
            try:
                pytesseract.get_tesseract_version()
                return True
            except Exception:
                continue
    return False
STOP = {"inc", "corp", "corporation", "co", "ltd", "llc", "sa", "the", "of", "and", "company",
        "services", "group", "personal", "banking", "airways"}


def ocr_tokens(rgb):
    """Words from the top 60% of the page, or None when OCR is unavailable."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return None
    h, w = rgb.shape[:2]
    top = Image.fromarray(rgb[: int(0.6 * h)])
    if w > 900:
        top = top.resize((900, int(top.height * 900 / w)))
    try:
        txt = pytesseract.image_to_string(top, config="--psm 11")
    except Exception:
        return None
    return re.findall(r"[a-z0-9]{3,}", txt.lower())[:150]


def extract(rgb, enc, use_ocr: bool = True, boxes=None, tokens=None) -> dict:
    """boxes: logo boxes (dataset/detector) or None for the heuristic.
    tokens: OCR words already computed for this image (skips OCR)."""
    regs = propose(rgb, boxes)
    crops = [rgb[y1:y2, x1:x2] for _, _, (x1, y1, x2, y2) in regs]
    P = enc.encode_many(crops, [k for k, _, _ in regs])
    if tokens is None and use_ocr:
        tokens = ocr_tokens(rgb)
    return {"regions": [(k, i, p) for (k, i, _), p in zip(regs, P)],
            "layout": layout_signature(rgb),
            "tokens": tokens,
            "n_logo": sum(1 for k, _, _ in regs if k == "logo"),
            "logo_src": 1.0 if boxes else 0.0,
            "boxes": [(k, i, b) for k, i, b in regs]}


class BrandBank:
    """Reference side: per brand, one patch bank per region kind (tiles per position)."""

    def __init__(self, feats_by_brand: dict):
        self.brands = sorted(feats_by_brand)
        self.bank = {}
        self.layouts = {}
        self.gvec = {}
        for b, feats in feats_by_brand.items():
            acc = defaultdict(list)
            for f in feats:
                for k, i, p in f["regions"]:
                    acc[("tile", i) if k == "tile" else (k, 0)].append(p)
            self.bank[b] = {key: np.concatenate(v) for key, v in acc.items()}
            self.layouts[b] = np.stack([f["layout"] for f in feats])
            self.gvec[b] = np.stack([_gvec(f) for f in feats])
        self.tokens = {b: self._brand_tokens(b) for b in self.brands}
        # one matrix per region kind holding every brand's patches, so a query region is
        # compared with all brands in a single matrix product
        self.cat = {}
        keys = sorted({k for b in self.brands for k in self.bank[b]}, key=str)
        for key in keys:
            have = [i for i, b in enumerate(self.brands) if key in self.bank[b]]
            mats = [self.bank[self.brands[i]][key] for i in have]
            off = np.cumsum([0] + [len(m) for m in mats[:-1]])
            self.cat[key] = (np.ascontiguousarray(np.concatenate(mats)), off, np.array(have))
        self.bank = None                      # free the per-brand copies

    def patches(self, key, brand):
        """this brand's reference patches for one region kind (or None)"""
        if key not in self.cat:
            return None
        R, off, have = self.cat[key]
        bi = self.brands.index(brand)
        pos = np.where(have == bi)[0]
        if not len(pos):
            return None
        j = pos[0]
        end = off[j + 1] if j + 1 < len(off) else len(R)
        return R[off[j]:end]

    @staticmethod
    def _brand_tokens(brand: str):
        t = re.findall(r"[a-z0-9]+", brand.lower())
        keep = [x for x in t if x not in STOP and len(x) >= 3]
        return keep or [x for x in t if len(x) >= 3]


def _gvec(f):
    P = next(p for k, _, p in f["regions"] if k == "page")
    v = P.mean(0)
    return v / (np.linalg.norm(v) + 1e-9)


def _maxsim(Q, R):
    return float((Q @ R.T).max(1).mean())


def _text_score(tokens, brand_tokens):
    if tokens is None or len(tokens) < 3 or not brand_tokens:
        return np.nan
    vals = []
    for bt in brand_tokens:
        best = max((SequenceMatcher(None, bt, t).ratio() for t in tokens), default=0.0)
        vals.append(best if best >= 0.78 else 0.0)
    return float(np.mean(vals))


def _region_scores(Q, bank, key, B):
    """-> (plain, weighted) arrays of length B (NaN for brands without this region)."""
    plain = np.full(B, np.nan, np.float32)
    wtd = np.full(B, np.nan, np.float32)
    if key not in bank.cat:
        return plain, wtd
    R, off, have = bank.cat[key]
    M = np.maximum.reduceat(Q @ R.T, off, axis=1)          # (patches, brands-with-key)
    plain[have] = M.mean(0)
    if M.shape[1] > 1:
        w = M.max(1) - M.mean(1)
        wtd[have] = (w @ M) / (w.sum() + 1e-9)
    else:
        wtd[have] = plain[have]
    return plain, wtd


def channels(q: dict, bank: BrandBank, return_regions: bool = False):
    """-> (n_brands, len(CHANNELS)) channel matrix in bank.brands order
    (and per-region scores for the heatmap if asked)."""
    B = len(bank.brands)
    by = defaultdict(list)
    for k, i, p in q["regions"]:
        by[k].append((i, p))
    C = np.full((B, len(CHANNELS)), np.nan, np.float32)
    C[:, 0], C[:, 7] = _region_scores(by["page"][0][1], bank, ("page", 0), B)
    C[:, 1], C[:, 8] = _region_scores(by["header"][0][1], bank, ("header", 0), B)
    if by["logo"]:
        lp, lw = zip(*[_region_scores(p, bank, ("logo", 0), B) for _, p in by["logo"]])
        with np.errstate(all="ignore"):
            C[:, 2] = _nanmax(np.stack(lp))
            C[:, 9] = _nanmax(np.stack(lw))
    tiles = {i: _region_scores(p, bank, ("tile", i), B) for i, p in by["tile"]}
    if tiles:
        C[:, 3] = _nanmean(np.stack([t[0] for t in tiles.values()]))
        C[:, 10] = _nanmean(np.stack([t[1] for t in tiles.values()]))
    gq = _gvec(q)
    for bi, b in enumerate(bank.brands):
        C[bi, 4] = _text_score(q["tokens"], bank.tokens[b])
        C[bi, 5] = float((bank.layouts[b] @ q["layout"]).max())
        C[bi, 6] = float((bank.gvec[b] @ gq).max())
    if return_regions:
        per_region = {b: {"header": C[bi, 1], "logo": C[bi, 2],
                          "tiles": {i: float(t[0][bi]) for i, t in tiles.items()}}
                      for bi, b in enumerate(bank.brands)}
        return C, per_region
    return C


def _nanmax(A):
    out = np.full(A.shape[1], np.nan, np.float32)
    ok = ~np.isnan(A).all(0)
    out[ok] = np.nanmax(A[:, ok], axis=0)
    return out


def _nanmean(A):
    out = np.full(A.shape[1], np.nan, np.float32)
    ok = ~np.isnan(A).all(0)
    out[ok] = np.nanmean(A[:, ok], axis=0)
    return out


def context(q: dict) -> np.ndarray:
    """Per-page facts the router may use to decide which evidence to trust."""
    n_tok = 0 if q["tokens"] is None else len(q["tokens"])
    return np.array([q["n_logo"], np.log1p(n_tok), q.get("logo_src", 0.0)], np.float32)