"""
Branch A (global appearance), Branch B (Webpage Visual DNA), Branch C (Visual
Hierarchy Fingerprint).

No branch consumes another branch's output. They read the same component set from
Stage 2 and nothing else, which is what makes the ablation a controlled experiment
rather than a comparison of differently trained systems.

Equation numbers refer to the project write-up.
"""

from __future__ import annotations

import re
from collections import Counter

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# Branch A — global appearance, Eqs. (1)-(2)
# --------------------------------------------------------------------------- #


class GlobalEncoder:
    """
    Maps a screenshot to an embedding; d(q) is the distance to the nearest reference.

    The published Branch A is a triplet network trained so that two screenshots of the
    *same website* sit closer than screenshots of different websites. That needs
    multiple pages per legitimate site, which this corpus does not have — every page
    here is a distinct phishing host. So the default is a frozen ImageNet encoder,
    which gives a usable global-appearance signal with no training, and
    `TripletHead` below is the trainable path for when per-website data exists.

    Swapping the encoder does not change anything downstream: Branch A's contract is
    one scalar distance per (query, reference brand) pair.
    """

    def __init__(self, arch: str = "resnet50", device: str | None = None):
        import torch
        import torchvision.models as models
        from torchvision import transforms

        if device is None:
            device = ("mps" if torch.backends.mps.is_available()
                      else "cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.torch = torch

        if arch == "resnet50":
            net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            net.fc = torch.nn.Identity()
        elif arch == "vgg16":
            net = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
            net.classifier = torch.nn.Sequential(*list(net.classifier.children())[:-1])
        else:
            raise ValueError(arch)
        self.net = net.eval().to(device)
        self.tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def embed(self, images: list, batch: int = 32) -> np.ndarray:
        """images: list of 224x224x3 uint8 RGB. Returns L2-normalised embeddings."""
        if not images:
            return np.zeros((0, 2048), dtype=np.float32)
        out = []
        with self.torch.no_grad():
            for i in range(0, len(images), batch):
                t = self.torch.stack([self.tf(im) for im in images[i:i + batch]])
                out.append(self.net(t.to(self.device)).cpu().numpy())
        f = np.vstack(out).astype(np.float32)
        return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-10)


class TripletHead:
    """
    The trainable Branch A, Eq. (1), for when per-website data is available.

    L = sum_i max(||f(a)-f(p)||^2 - ||f(a)-f(n)||^2 + alpha, 0)

    The hinge is what does the work: once the negative is farther than the positive
    by the margin, the triplet stops contributing gradient and training concentrates
    on confusable pairs. Training is two-phase — uniform sampling, then hard-example
    mining driven by the current checkpoint.

    Left unfit here deliberately: positives must be two pages of the SAME website,
    and this corpus has one page per phishing host. Training it on same-brand
    phishing pairs would mean training on phishing, which reintroduces exactly the
    distribution shift the reference-based design exists to avoid.
    """

    def __init__(self, backbone: GlobalEncoder, dim: int = 128, margin: float = 2.2):
        import torch
        self.torch = torch
        self.backbone = backbone
        self.margin = margin
        self.head = torch.nn.Sequential(
            torch.nn.Linear(2048, 512), torch.nn.ReLU(), torch.nn.Linear(512, dim)
        ).to(backbone.device)

    def loss(self, a, p, n):
        t = self.torch
        d_pos = ((a - p) ** 2).sum(1)
        d_neg = ((a - n) ** 2).sum(1)
        return t.clamp(d_pos - d_neg + self.margin, min=0).sum()


def branch_a_distance(q_emb: np.ndarray, ref_emb: np.ndarray,
                      ref_brands: np.ndarray, brands: list) -> np.ndarray:
    """
    Eq. (2): d(q, r) = min over that brand's references of ||f(q) - f(s)||.

    Returns (n_queries, n_brands) of minimum distances.
    """
    # ||a-b||^2 = 2 - 2 a.b for unit vectors
    sim = q_emb @ ref_emb.T
    dist = np.sqrt(np.maximum(2.0 - 2.0 * sim, 0.0))
    out = np.full((len(q_emb), len(brands)), np.inf, dtype=np.float32)
    for bi, b in enumerate(brands):
        cols = np.where(ref_brands == b)[0]
        if len(cols):
            out[:, bi] = dist[:, cols].min(axis=1)
    return out


# --------------------------------------------------------------------------- #
# Branch B — Webpage Visual DNA, Eqs. (3)-(11)
# --------------------------------------------------------------------------- #

def logo_similarity(q_logo: np.ndarray | None, r_logos: list) -> float:
    """
    Eq. (3): cosine similarity between logo embeddings, max over the brand's logos.

    Cosine rather than Euclidean because these embeddings encode identity by
    direction while magnitude drifts with rendering scale.
    """
    if q_logo is None or not r_logos:
        return np.nan                      # masked, not zeroed
    R = np.vstack(r_logos)
    return float(np.max(R @ q_logo))


def emd_visual_similarity(sig_a: np.ndarray, sig_b: np.ndarray,
                          p: float = 0.6, q: float = 0.4,
                          theta: float = 1.0) -> float:
    """
    Eqs. (4)-(8): EMD over colour+coordinate signatures, mapped to a similarity.

    ND_col and ND_cen are normalised by the maximum attainable colour distance and
    the image diagonal respectively, so both land in [0,1]; p and q trade off *what*
    colours appear against *where* they appear. cv2.EMD solves the transport program.
    """
    if sig_a is None or sig_b is None or len(sig_a) == 0 or len(sig_b) == 0:
        return np.nan

    # cv2.EMD takes [weight, f1..fk] and uses an internal ground metric, so the
    # colour/position trade-off is applied by scaling the feature axes instead.
    a = sig_a.copy()
    b = sig_b.copy()
    scale = np.array([1.0,
                      p / np.sqrt(3), p / np.sqrt(3), p / np.sqrt(3),
                      q / np.sqrt(2), q / np.sqrt(2)], dtype=np.float32)
    a[:, 1:] *= scale[1:]
    b[:, 1:] *= scale[1:]

    try:
        dist, _, _ = cv2.EMD(a, b, cv2.DIST_L2)
    except cv2.error:
        return np.nan
    return float(np.clip(1.0 - (dist / theta), 0.0, 1.0))


def phash64(patch: np.ndarray) -> np.ndarray | None:
    """DCT perceptual hash, Eq. (9) operand. Low-frequency coefficients only."""
    if patch is None or patch.size == 0 or patch.shape[0] < 2 or patch.shape[1] < 2:
        return None
    g = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8].flatten()
    return (d > np.median(d[1:])).astype(np.uint8)


def hash_agreement(h1: np.ndarray | None, h2: np.ndarray | None) -> float:
    """Eq. (9): alpha_H = (n - Hamming) / n. Survives rescaling and small shifts."""
    if h1 is None or h2 is None:
        return np.nan
    n = len(h1)
    return float((n - int(np.count_nonzero(h1 ^ h2))) / n)


def component_appearance(q_comps: list, r_comps_list: list) -> float:
    """
    Mean of Eq. (9) over type-matched components, best-match per query component.

    Compares like with like: a logo is only ever scored against a logo.
    """
    if not q_comps or not r_comps_list:
        return np.nan
    scores = []
    for qc in q_comps:
        qh = qc.get("hash")
        if qh is None:
            continue
        best = np.nan
        for rc_list in r_comps_list:
            for rc in rc_list:
                if rc["ctype"] != qc["ctype"] or rc.get("hash") is None:
                    continue
                s = hash_agreement(qh, rc["hash"])
                if not np.isnan(s) and (np.isnan(best) or s > best):
                    best = s
        if not np.isnan(best):
            scores.append(best)
    return float(np.mean(scores)) if scores else np.nan


# --- Eq. (10): CSS comparison-units ---------------------------------------- #

_RULE_RE = re.compile(r"([^{}]+)\{([^{}]*)\}", re.S)
_DECL_RE = re.compile(r"([\w-]+)\s*:\s*([^;]+)")
_W = {"tag": 1.0, "class": 2.0, "id": 3.0, "other": 0.5, "inline": 1.5}


def css_units(css: str) -> Counter:
    """
    Decompose CSS into comparison-units: (property, value, selector-kind).

    Each unit is weighted by the kind of selector carrying it — Tag, Class, ID or
    Other — which is the complexity score S_A in Eq. (10).
    """
    units: Counter = Counter()
    if not css:
        return units
    for sel_blob, body in _RULE_RE.findall(css[:400_000]):
        for sel in sel_blob.split(","):
            sel = sel.strip()
            if not sel:
                continue
            if sel.startswith("#"):
                kind = "id"
            elif sel.startswith("."):
                kind = "class"
            elif re.match(r"^[a-zA-Z][\w-]*$", sel):
                kind = "tag"
            else:
                kind = "other"
            for prop, val in _DECL_RE.findall(body):
                units[(prop.strip().lower(),
                       re.sub(r"\s+", " ", val.strip().lower())[:60],
                       kind)] += 1
    return units


_STYLE_BLOCK_RE = re.compile(r"<style[^>]*>(.*?)</style>", re.S | re.I)
_INLINE_RE = re.compile(r"""\sstyle\s*=\s*["\']([^"\']{1,400})["\']""", re.I)


def css_units_from_html(html: str) -> Counter:
    """
    Recover comparison-units from the page source itself.

    Standalone stylesheets are captured for only 9.3% of the corpus, and ~3% survive
    deduplication, which leaves Eq. (10) with almost nothing to score. The markup is
    present on 98.5% of samples and carries most of the same information in <style>
    blocks and inline style attributes, so both are parsed here.

    Inline declarations get their own selector kind: they are maximally specific but
    apply to exactly one element, so they are weighted between tag and class rather
    than like an ID.
    """
    units: Counter = Counter()
    if not html:
        return units
    head = html[:600_000]

    for block in _STYLE_BLOCK_RE.findall(head):
        units.update(css_units(block))

    for decls in _INLINE_RE.findall(head):
        for prop, val in _DECL_RE.findall(decls):
            units[(prop.strip().lower(),
                   re.sub(r"\s+", " ", val.strip().lower())[:60],
                   "inline")] += 1
    return units


def css_similarity(units_a: Counter, units_b: Counter) -> float:
    """
    Eq. (10): Sim(A,B) = S_match / min(S_A, S_B).

    Normalising by the *minimum* blocks the evasion where an attacker ships very few
    CSS rules to depress the denominator.
    """
    if not units_a or not units_b:
        return np.nan
    def score(u):
        return sum(_W[k[2]] * c for k, c in u.items())
    sa, sb = score(units_a), score(units_b)
    if sa <= 0 or sb <= 0:
        return np.nan
    shared = sum(_W[k[2]] * min(units_a[k], units_b[k])
                 for k in (units_a.keys() & units_b.keys()))
    return float(min(shared / min(sa, sb), 1.0))


def assemble_dna(logo_sim, vs, alpha_h, css_sim) -> np.ndarray:
    """
    Eq. (11): v_DNA = (sim_logo, VS, alpha_H_bar, Sim_css).

    All four already fall in [0,1], so nothing is rescaled. Unavailable channels stay
    NaN — masked, not zeroed — so a missing cue is never read as evidence of
    dissimilarity. The fusion layer handles the mask.
    """
    return np.array([logo_sim, vs, alpha_h, css_sim], dtype=np.float32)


# --------------------------------------------------------------------------- #
# Branch C — Visual Hierarchy Fingerprint, Eq. (12)
# --------------------------------------------------------------------------- #

def build_tree(comps: list, max_nodes: int = 48) -> dict:
    """
    Assemble components into a visual tree.

    Node selection is ancestor-preserving. Taking the top-N components by prominence
    and building a tree over just those produced forests, not trees: prominence is
    dominated by area, so the survivors were mostly large siblings and the nesting was
    discarded along with the smaller contained boxes. Measured on 48 pages, 46% of the
    resulting trees had depth <= 1 and averaged 5.4 roots, which collapses Eq. (12)
    into a flat set comparison.

    So the containment forest is built over the full component set first, then pruned
    to the most prominent nodes *plus every ancestor of a kept node*, which keeps the
    paths that carry the hierarchy.

    The node budget is the binding constraint, not the component supply: pages carry
    up to ~130 components with raw containment depth to 23, so a 24-node cap chosen by
    an area-dominated prominence score kept only shallow ancestors. 48 recovers most
    of the available depth while keeping the O(m*n) alignment affordable.
    """
    if not comps:
        return {"nodes": [], "roots": []}

    # Parent = smallest box that strictly contains this one, over ALL components.
    n_all = len(comps)
    areas = [c.area for c in comps]
    parent_of = [None] * n_all
    for i in range(n_all):
        best, best_area = None, np.inf
        for j in range(n_all):
            if i == j:
                continue
            if areas[j] > areas[i] and _box_contains(comps[j].box, comps[i].box):
                if areas[j] < best_area:
                    best, best_area = j, areas[j]
        parent_of[i] = best

    # Keep the most prominent nodes, then re-add every ancestor so paths stay intact.
    order = sorted(range(n_all), key=lambda i: -comps[i].prominence)
    keep = set(order[:max_nodes])
    for i in list(keep):
        a = parent_of[i]
        while a is not None and a not in keep:
            keep.add(a)
            a = parent_of[a]

    sel = sorted(keep, key=lambda i: -comps[i].prominence)
    remap = {old: new for new, old in enumerate(sel)}

    nodes = []
    for rank, old in enumerate(sel):
        c = comps[old]
        nodes.append({
            "box": c.box, "ctype": c.ctype, "rank": rank,
            "hash": phash64(c.patch), "children": [],
            "area": c.area, "cx": c.cx,
            "parent": remap.get(parent_of[old]) if parent_of[old] is not None else None,
        })

    for i, n in enumerate(nodes):
        if n["parent"] is not None:
            nodes[n["parent"]]["children"].append(i)
    roots = [i for i, n in enumerate(nodes) if n["parent"] is None]

    # Horizontal order is part of the alignment constraint, so sort siblings by x.
    for n in nodes:
        n["children"].sort(key=lambda k: nodes[k]["cx"])
    roots.sort(key=lambda k: nodes[k]["cx"])
    return {"nodes": nodes, "roots": roots}


def _box_contains(a, b, tol: float = 2.0) -> bool:
    return (a[0] - tol <= b[0] and a[1] - tol <= b[1] and
            a[2] + tol >= b[2] and a[3] + tol >= b[3])


def _node_match(n1: dict, n2: dict, hamming_thresh: int = 26) -> bool:
    """
    Two nodes match when their types agree and their Hamming distance is below D.

    D is set from the observed distribution, not guessed. Over 400 sampled nodes the
    pairwise Hamming distance has mean 31.1 with 5th percentile 24, so the original
    D=20 admitted only 1.5% of pairs: almost nothing ever matched, every aligned node
    was charged as an update, ted saturated near its maximum and s_hier carried no
    signal. D=26 sits near the 10th percentile.
    """
    if n1["ctype"] != n2["ctype"]:
        return False
    h1, h2 = n1.get("hash"), n2.get("hash")
    if h1 is None or h2 is None:
        return False
    return int(np.count_nonzero(h1 ^ h2)) <= hamming_thresh


def tree_edit_similarity(t1: dict, t2: dict) -> tuple:
    """
    Eq. (12), returned as (s_hier, s_struct, s_appear).

    Alignment is one-to-one, preserves horizontal order and preserves ancestry. The
    two operation classes are counted separately because they mean different things:
    insert/delete signals *structural* divergence, update signals *appearance*
    divergence at a matching structural position.
    """
    n1, n2 = t1["nodes"], t2["nodes"]
    if not n1 or not n2:
        return np.nan, 0, 0

    def seq(t):
        """Pre-order walk preserving horizontal order, carrying depth."""
        out = []
        def rec(i, d):
            out.append((i, d))
            for c in t["nodes"][i]["children"]:
                rec(c, d + 1)
        for r in t["roots"]:
            rec(r, 0)
        return out

    s1, s2 = seq(t1), seq(t2)

    # Order- and ancestry-preserving alignment is an LCS over (type, depth)-compatible
    # nodes; the remainder are insertions/deletions, matched-but-different are updates.
    m, n = len(s1), len(s2)
    dp = np.zeros((m + 1, n + 1), dtype=np.int32)
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            a, da = s1[i - 1]
            b, db = s2[j - 1]
            ok = n1[a]["ctype"] == n2[b]["ctype"] and abs(da - db) <= 1
            dp[i, j] = max(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1] + (1 if ok else 0))

    aligned = int(dp[m, n])
    structural = (m - aligned) + (n - aligned)     # insertions + deletions

    # Among aligned positions, count those whose appearance disagrees.
    updates = 0
    i, j = m, n
    while i > 0 and j > 0:
        a, da = s1[i - 1]
        b, db = s2[j - 1]
        ok = n1[a]["ctype"] == n2[b]["ctype"] and abs(da - db) <= 1
        if ok and dp[i, j] == dp[i - 1, j - 1] + 1:
            if not _node_match(n1[a], n2[b]):
                updates += 1
            i, j = i - 1, j - 1
        elif dp[i - 1, j] >= dp[i, j - 1]:
            i -= 1
        else:
            j -= 1

    denom = max(m, n)
    s_hier = float(np.clip(1.0 - (structural + updates) / denom, 0.0, 1.0))

    # The paper counts the two operation classes separately because they mean
    # different things, so they are exposed as separate features rather than summed
    # into one scalar. Collapsing them forces fusion to give structural and
    # appearance divergence a single shared weight.
    s_struct = float(np.clip(1.0 - structural / denom, 0.0, 1.0))
    s_appear = float(np.clip(1.0 - updates / max(aligned, 1), 0.0, 1.0)) \
        if aligned else np.nan
    return s_hier, s_struct, s_appear
