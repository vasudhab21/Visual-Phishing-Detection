"""
End-to-end orchestrator.

Builds the reference side once (brand profiles), then scores queries against every
candidate brand through Branches A, B and C, fuses, decides, and explains.

The branch feature block per (query, candidate brand) pair is:

    z = [ d_global, logo_sim, emd_vs, alpha_h, css_sim, s_hier ]
          Branch A  |------------ Branch B -----------|  Branch C

which is Eq. (13)'s concatenation. Ablations switch whole blocks off by column.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict

import numpy as np

from .branches import (GlobalEncoder, branch_a_distance, build_tree,
                       component_appearance, css_similarity, css_units,
                       css_units_from_html, emd_visual_similarity,
                       logo_similarity, phash64, tree_edit_similarity)
from .decide import FEATURE_NAMES
from .stages import assert_symmetric, component_source, stage1, stage2

BRANCH_COLS = {"A": [0], "B": [1, 2, 3, 4], "C": [5, 6]}


# --------------------------------------------------------------------------- #

def profile_sample(sample, encoder: GlobalEncoder | None = None,
                   max_nodes: int = 48, detector=None,
                   source: str = "auto",
                   source_name: str | None = None) -> dict | None:
    """
    Run Stages 1-2 and precompute everything both sides of a comparison need.

    Reference-side profiles are built once offline; only the query side is computed
    at runtime, which is what keeps the EMD term affordable.

    `detector` and `source` are forwarded to Stage 2 and must match on the
    reference and query sides -- see `stages.assert_symmetric`. The resolved
    source is recorded on the profile so callers can check rather than assume.
    `source_name` overrides that recorded label, which lets two different
    external detectors be told apart rather than both reading as "detector".
    """
    norm = stage1(sample.shot_path)
    if norm is None:
        return None
    comps = stage2(sample, norm, detector=detector, source=source)

    logos = [c for c in comps if c.ctype == "logo"]
    comp_recs = [{"ctype": c.ctype, "hash": phash64(c.patch), "key": c.key()}
                 for c in comps[:max_nodes]]

    # Prefer the captured stylesheet; fall back to <style> blocks and inline
    # attributes in the markup, which exist on 98.5% of samples rather than 9.3%.
    units = css_units(sample.read_css()) if sample.has_css else Counter()
    if not units and sample.has_html:
        units = css_units_from_html(sample.read_html())

    return {
        "sample_id": sample.sample_id,
        "brand": sample.brand,
        "host": sample.host,
        "component_source": source_name or component_source(detector, source),
        "cnn": norm.cnn,
        "signature": norm.signature,
        "comps": comps,
        "comp_recs": comp_recs,
        "tree": build_tree(comps, max_nodes=max_nodes),
        "logo_patch": logos[0].patch if logos else None,
        "css_units": units,
        "shape": (norm.height, norm.width),
        "rgb": norm.rgb,
    }


def embed_logos(profiles: list, encoder: GlobalEncoder) -> None:
    """Attach a logo embedding to each profile that has a logo patch (Eq. 3)."""
    import cv2
    idx, patches = [], []
    for i, p in enumerate(profiles):
        lp = p.get("logo_patch")
        if lp is not None and lp.size and lp.shape[0] >= 4 and lp.shape[1] >= 4:
            idx.append(i)
            patches.append(cv2.resize(lp, (224, 224), interpolation=cv2.INTER_AREA))
    embs = encoder.embed(patches) if patches else np.zeros((0, 2048), np.float32)
    for p in profiles:
        p["logo_emb"] = None
    for k, i in enumerate(idx):
        profiles[i]["logo_emb"] = embs[k]


class BrandReference:
    """The reference side: per-brand profiles plus the brand -> domain map."""

    def __init__(self, profiles: list, brands: list, brand_domains: dict):
        self.brands = brands
        self.brand_domains = brand_domains
        self.by_brand = defaultdict(list)
        for p in profiles:
            if p["brand"] in set(brands):
                self.by_brand[p["brand"]].append(p)
        self.profiles = profiles

    def logo_embs(self, brand: str) -> list:
        return [p["logo_emb"] for p in self.by_brand[brand] if p.get("logo_emb") is not None]


# --------------------------------------------------------------------------- #

def score_pair(qp: dict, refs: list) -> np.ndarray:
    """
    All six branch features for one query against one candidate brand.

    Each Branch-B channel takes the best match over that brand's references, since
    a brand legitimately renders several ways and any one of them is a valid match.
    NaN means the channel is unavailable, which the fusion layer masks.
    """
    # --- Branch B ch.1: logo identity, Eq. (3)
    r_logos = [r["logo_emb"] for r in refs if r.get("logo_emb") is not None]
    q_logos = qp.get("logo_embs")
    if q_logos is None:
        q_logos = [qp.get("logo_emb")] if qp.get("logo_emb") is not None else []
    logo_vals = [logo_similarity(q, r_logos) for q in q_logos]
    logo_vals = [v for v in logo_vals if not np.isnan(v)]
    logo_sim = float(np.max(logo_vals)) if logo_vals else np.nan

    # --- Branch B ch.2: colour and spatial layout, Eqs. (4)-(8)
    vs_vals = [emd_visual_similarity(qp["signature"], r["signature"]) for r in refs]
    vs_vals = [v for v in vs_vals if not np.isnan(v)]
    emd_vs = float(np.max(vs_vals)) if vs_vals else np.nan

    # --- Branch B ch.3: component appearance, Eq. (9)
    alpha_h = component_appearance(qp["comp_recs"], [r["comp_recs"] for r in refs])

    # --- Branch B ch.4: typography and style, Eq. (10)
    css_vals = [css_similarity(qp["css_units"], r["css_units"]) for r in refs]
    css_vals = [v for v in css_vals if not np.isnan(v)]
    css_sim = float(np.max(css_vals)) if css_vals else np.nan

    # --- Branch C: hierarchy fingerprint, Eq. (12)
    # Structural and appearance divergence are kept apart: insertions/deletions and
    # updates mean different things, so fusion weights them separately. The pair is
    # taken from whichever reference gives the best combined hierarchy agreement.
    best, s_struct, s_appear = -1.0, np.nan, np.nan
    for r in refs:
        h, st, ap = tree_edit_similarity(qp["tree"], r["tree"])
        if not np.isnan(h) and h > best:
            best, s_struct, s_appear = h, st, ap

    return np.array([np.nan, logo_sim, emd_vs, alpha_h, css_sim, s_struct, s_appear],
                    dtype=np.float32)


def build_feature_tensor(q_profiles: list, reference: BrandReference,
                         encoder: GlobalEncoder, log=print,
                         strict_source: bool = True) -> tuple:
    """
    Returns X of shape (n_queries, n_brands, 7) and per-query metadata.

    Column 0 (Branch A) is filled in bulk from the global embeddings; the rest are
    computed per (query, brand) pair.

    Both sides must have had their components extracted the same way. See
    `stages.assert_symmetric` for why: a ground-truth reference compared against
    a heuristically-guessed query measures the extractor gap, not the page gap.
    """
    brands = reference.brands

    q_src = {p.get("component_source", "annotations") for p in q_profiles}
    r_src = {p.get("component_source", "annotations") for p in reference.profiles}
    for qs in sorted(q_src):
        for rs in sorted(r_src):
            assert_symmetric(rs, qs, strict=strict_source)
    if len(q_src | r_src) == 1:
        log(f"  component source: {(q_src | r_src).pop()} (symmetric)")

    # ---- Branch A in bulk, Eq. (2)
    t0 = time.perf_counter()
    q_emb = encoder.embed([p["cnn"] for p in q_profiles])
    r_emb = encoder.embed([p["cnn"] for p in reference.profiles])
    r_brands = np.array([p["brand"] for p in reference.profiles])
    d_global = branch_a_distance(q_emb, r_emb, r_brands, brands)
    log(f"  Branch A: {len(q_profiles)}x{len(brands)} distances "
        f"in {time.perf_counter()-t0:.1f}s")

    # ---- Branches B and C per pair
    t0 = time.perf_counter()
    X = np.full((len(q_profiles), len(brands), len(FEATURE_NAMES)), np.nan,
                dtype=np.float32)
    for qi, qp in enumerate(q_profiles):
        for bi, b in enumerate(brands):
            refs = reference.by_brand.get(b, [])
            if not refs:
                continue
            X[qi, bi] = score_pair(qp, refs)
        X[qi, :, 0] = d_global[qi]
        if (qi + 1) % 20 == 0:
            el = time.perf_counter() - t0
            log(f"  B+C: {qi+1}/{len(q_profiles)} queries  "
                f"({el/(qi+1):.2f}s/query)")
    log(f"  Branches B+C done in {time.perf_counter()-t0:.1f}s")

    meta = [{"sample_id": p["sample_id"], "brand": p["brand"], "host": p["host"]}
            for p in q_profiles]
    return X, meta


def flatten_for_fusion(X: np.ndarray, meta: list, brands: list) -> tuple:
    """
    Turn the (query, brand, feature) tensor into fusion training rows.

    One row per (query, candidate brand). The label is 1 when the candidate is the
    query's true brand. This is how g(.) learns to separate a real brand match from
    a plausible-looking wrong one.
    """
    n_q, n_b, n_f = X.shape
    rows = X.reshape(n_q * n_b, n_f)
    q_idx = np.repeat(np.arange(n_q), n_b)
    b_idx = np.tile(np.arange(n_b), n_q)
    truth = np.array([brands.index(m["brand"]) if m["brand"] in brands else -1
                      for m in meta])
    y = (truth[q_idx] == b_idx).astype(np.int32)
    return rows, y, q_idx, b_idx


def mask_branches(X: np.ndarray, use: set) -> np.ndarray:
    """Switch whole branches off by column, for the ablation."""
    out = X.copy()
    for name, cols in BRANCH_COLS.items():
        if name not in use:
            out[..., cols] = np.nan
    return out
