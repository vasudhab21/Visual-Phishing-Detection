"""
Baseline brand-retrieval methods, re-run under this project's protocol.

Why reimplement rather than cite
--------------------------------
Tables II and III of the paper quote numbers from different papers, measured on
different reference lists, with different splits. They cannot be ranked against
each other, and none of them was produced under the deduplication control this
corpus demands. Quoting them next to a number produced here would be comparing
measurements of different things.

So every baseline is re-run on the same split, against the same reference list,
with the same deduplication, and timed on the same machine. What is reproduced
here is each method's *representation*, which is the part the comparison is
about -- not the original authors' full systems.

The set mirrors the representations in Table III, so the ordering produced here
can be read against the published ordering:

    EMD        colour+spatial Earth Mover's Distance      Fu et al. [1]
    HOG        histogram of oriented gradients            LogoSENSE [9]
    ORB        keypoint matching                          SIFT-family [3][4]
    SIFT       keypoint matching, when opencv provides it
    VGG16      off-the-shelf CNN features
    ResNet50   off-the-shelf CNN features (the project's own frozen Branch A)
    Triplet    VisualPhishNet-style learned embedding [11], when trained

Common contract
---------------
Every baseline implements:

    fit(ref_profiles, brands)   -> self      build the reference side
    rank(query_profiles)        -> (n_q, n_brands) float array

Higher is a better match, always, including for the methods whose natural output
is a distance. Scores are NOT calibrated across methods and must not be compared
as absolute numbers -- only the induced ranking is meaningful, which is why the
metrics module reads top-k and AUC rather than raw score.
"""

from __future__ import annotations

import time
from collections import defaultdict

import cv2
import numpy as np

from .branches import GlobalEncoder, emd_visual_similarity


# --------------------------------------------------------------------------- #

class Baseline:
    """Interface plus the per-brand bookkeeping every baseline needs."""

    name = "base"
    #: human-readable note carried into the results file
    note = ""

    def __init__(self):
        self.brands: list = []
        self.by_brand: dict = defaultdict(list)
        self.fit_seconds = 0.0
        self.query_seconds = 0.0
        self._n_queries = 0

    def fit(self, ref_profiles: list, brands: list):
        t0 = time.perf_counter()
        self.brands = list(brands)
        self.by_brand = defaultdict(list)
        self._fit(ref_profiles, brands)
        self.fit_seconds = time.perf_counter() - t0
        return self

    def rank(self, query_profiles: list) -> np.ndarray:
        t0 = time.perf_counter()
        out = self._rank(query_profiles)
        self.query_seconds = time.perf_counter() - t0
        self._n_queries = len(query_profiles)
        return out

    @property
    def seconds_per_page(self) -> float:
        """Query-side cost only. Reference building is offline and amortised."""
        return self.query_seconds / max(self._n_queries, 1)

    # -- subclass hooks --
    def _fit(self, ref_profiles, brands):
        raise NotImplementedError

    def _rank(self, query_profiles) -> np.ndarray:
        raise NotImplementedError

    # -- helper --
    def _empty(self, n_q: int) -> np.ndarray:
        return np.full((n_q, len(self.brands)), -np.inf, dtype=np.float32)


# --------------------------------------------------------------------------- #
# 1. EMD — Fu, Liu and Deng 2006 [1]
# --------------------------------------------------------------------------- #

class EMDBaseline(Baseline):
    """
    Colour-and-position Earth Mover's Distance over the degraded palette.

    This is the same computation Branch B's `emd_vs` channel performs, run on its
    own so the paper can report what the 2006 representation achieves unaided.
    Signatures are already built by Stage 1, so nothing is recomputed here.
    """

    name = "EMD"
    note = "Fu et al. 2006, colour+spatial signature transport"

    def _fit(self, ref_profiles, brands):
        keep = set(brands)
        for p in ref_profiles:
            if p["brand"] in keep and p.get("signature") is not None:
                self.by_brand[p["brand"]].append(p["signature"])

    def _rank(self, query_profiles):
        S = self._empty(len(query_profiles))
        for qi, q in enumerate(query_profiles):
            sig = q.get("signature")
            if sig is None or len(sig) == 0:
                continue
            for bi, b in enumerate(self.brands):
                vals = [emd_visual_similarity(sig, r) for r in self.by_brand.get(b, [])]
                vals = [v for v in vals if not np.isnan(v)]
                if vals:
                    S[qi, bi] = max(vals)
        return S


# --------------------------------------------------------------------------- #
# 2. HOG — LogoSENSE [9]
# --------------------------------------------------------------------------- #

class HOGBaseline(Baseline):
    """
    Histogram of oriented gradients over the normalised page, cosine-matched.

    LogoSENSE applies HOG to logo regions; applied to the whole page it is the
    page-level gradient-structure baseline that Table III reports at 27.61%.
    Operating on the same 224x224 view every other method sees keeps the
    comparison about the representation rather than about the crop.
    """

    name = "HOG"
    note = "LogoSENSE-style HOG descriptor, cosine nearest-reference"

    def __init__(self, win: int = 128):
        super().__init__()
        self.win = win
        # 128x128 window, 16x16 block, 8x8 stride, 8x8 cell, 9 bins
        self._hog = cv2.HOGDescriptor((win, win), (16, 16), (8, 8), (8, 8), 9)

    def _describe(self, cnn: np.ndarray) -> np.ndarray | None:
        if cnn is None or cnn.size == 0:
            return None
        g = cv2.cvtColor(cnn, cv2.COLOR_RGB2GRAY)
        g = cv2.resize(g, (self.win, self.win), interpolation=cv2.INTER_AREA)
        v = self._hog.compute(g)
        if v is None or v.size == 0:
            return None
        v = v.ravel().astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-10)

    def _fit(self, ref_profiles, brands):
        keep = set(brands)
        for p in ref_profiles:
            if p["brand"] not in keep:
                continue
            d = self._describe(p.get("cnn"))
            if d is not None:
                self.by_brand[p["brand"]].append(d)
        self._mat = {b: np.vstack(v) for b, v in self.by_brand.items() if v}

    def _rank(self, query_profiles):
        S = self._empty(len(query_profiles))
        for qi, q in enumerate(query_profiles):
            d = self._describe(q.get("cnn"))
            if d is None:
                continue
            for bi, b in enumerate(self.brands):
                M = self._mat.get(b)
                if M is not None and len(M):
                    S[qi, bi] = float(np.max(M @ d))
        return S


# --------------------------------------------------------------------------- #
# 3/4. Keypoint matching — ORB and SIFT [3][4]
# --------------------------------------------------------------------------- #

class KeypointBaseline(Baseline):
    """
    Local keypoint matching with Lowe's ratio test.

    The score is the count of mutually-consistent matches, normalised by the
    query's keypoint count, so a page that simply yields more keypoints does not
    automatically rank higher. This is the family Table III reports at 24.9%
    (ORB) and 6.55% (SURF).

    SURF itself is unavailable in stock OpenCV builds (patented, moved to
    contrib/nonfree); SIFT is available in modern OpenCV and is the closer
    stand-in. Which one ran is recorded in `note` so the paper can say so.
    """

    def __init__(self, kind: str = "ORB", n_features: int = 300,
                 ratio: float = 0.75):
        super().__init__()
        self.kind = kind.upper()
        self.ratio = ratio
        if self.kind == "ORB":
            self.det = cv2.ORB_create(nfeatures=n_features)
            self.norm = cv2.NORM_HAMMING
        elif self.kind == "SIFT":
            if not hasattr(cv2, "SIFT_create"):
                raise RuntimeError("this OpenCV build has no SIFT")
            self.det = cv2.SIFT_create(nfeatures=n_features)
            self.norm = cv2.NORM_L2
        else:
            raise ValueError(f"unknown keypoint detector: {kind}")
        self.name = self.kind
        self.note = f"{self.kind} keypoints, Lowe ratio {ratio}"

    def _describe(self, cnn):
        if cnn is None or cnn.size == 0:
            return None
        g = cv2.cvtColor(cnn, cv2.COLOR_RGB2GRAY)
        _, des = self.det.detectAndCompute(g, None)
        return des

    def _fit(self, ref_profiles, brands):
        keep = set(brands)
        for p in ref_profiles:
            if p["brand"] not in keep:
                continue
            des = self._describe(p.get("cnn"))
            if des is not None and len(des) >= 2:
                self.by_brand[p["brand"]].append(des)
        self.matcher = cv2.BFMatcher(self.norm, crossCheck=False)

    def _score(self, q_des, r_des) -> float:
        if q_des is None or r_des is None or len(q_des) < 2 or len(r_des) < 2:
            return 0.0
        try:
            knn = self.matcher.knnMatch(q_des, r_des, k=2)
        except cv2.error:
            return 0.0
        good = 0
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < self.ratio * n.distance:
                good += 1
        return good / max(len(q_des), 1)

    def _rank(self, query_profiles):
        S = self._empty(len(query_profiles))
        for qi, q in enumerate(query_profiles):
            q_des = self._describe(q.get("cnn"))
            if q_des is None:
                continue
            for bi, b in enumerate(self.brands):
                vals = [self._score(q_des, r) for r in self.by_brand.get(b, [])]
                if vals:
                    S[qi, bi] = max(vals)
        return S


# --------------------------------------------------------------------------- #
# 5. Off-the-shelf CNN features
# --------------------------------------------------------------------------- #

class CNNBaseline(Baseline):
    """
    Frozen ImageNet features, nearest reference by cosine similarity.

    With arch='resnet50' this is exactly the project's own Branch A, which makes
    it the M0 of the ablation as well as a baseline in its own right. Reporting
    it in both roles is deliberate: it is the line every proposed gain is
    measured against, so it should be visible in both tables.
    """

    def __init__(self, arch: str = "resnet50", encoder: GlobalEncoder | None = None):
        super().__init__()
        self.arch = arch
        self.name = {"resnet50": "ResNet50", "vgg16": "VGG16"}.get(arch, arch)
        self.note = f"frozen ImageNet {arch} features, cosine nearest-reference"
        self.encoder = encoder or GlobalEncoder(arch=arch)

    def _fit(self, ref_profiles, brands):
        keep = set(brands)
        rows = [p for p in ref_profiles if p["brand"] in keep and p.get("cnn") is not None]
        if not rows:
            self.ref_emb = np.zeros((0, 1), np.float32)
            self.ref_brands = np.array([])
            return
        self.ref_emb = self.encoder.embed([p["cnn"] for p in rows])
        self.ref_brands = np.array([p["brand"] for p in rows])

    def _rank(self, query_profiles):
        S = self._empty(len(query_profiles))
        rows = [p for p in query_profiles if p.get("cnn") is not None]
        if not rows or len(self.ref_emb) == 0:
            return S
        q_emb = self.encoder.embed([p["cnn"] for p in rows])
        sim = q_emb @ self.ref_emb.T
        idx = [i for i, p in enumerate(query_profiles) if p.get("cnn") is not None]
        for bi, b in enumerate(self.brands):
            cols = np.where(self.ref_brands == b)[0]
            if len(cols):
                S[idx, bi] = sim[:, cols].max(axis=1)
        return S


# --------------------------------------------------------------------------- #
# 6. Trained triplet embedding — VisualPhishNet [11]
# --------------------------------------------------------------------------- #

class TripletBaseline(Baseline):
    """
    A trained metric embedding, Eq. (1). Wraps an already-fitted TripletHead.

    Separate from CNNBaseline because the difference between them is the whole
    argument of Table III: the same backbone, with and without the metric
    objective. Training lives in `scripts/train_triplet.py`; this class only
    consumes the result, so an untrained project can leave it out of the run
    without touching the rest of the harness.
    """

    name = "Triplet"
    note = "VisualPhishNet-style trained triplet embedding, Eq. (1)"

    def __init__(self, head, encoder: GlobalEncoder):
        super().__init__()
        self.head = head
        self.encoder = encoder

    def _project(self, cnns: list) -> np.ndarray:
        base = self.encoder.embed(cnns)
        torch = self.head.torch
        with torch.no_grad():
            t = torch.from_numpy(base).to(self.head.backbone.device)
            z = self.head.head(t).cpu().numpy().astype(np.float32)
        return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-10)

    def _fit(self, ref_profiles, brands):
        keep = set(brands)
        rows = [p for p in ref_profiles if p["brand"] in keep and p.get("cnn") is not None]
        if not rows:
            self.ref_emb = np.zeros((0, 1), np.float32)
            self.ref_brands = np.array([])
            return
        self.ref_emb = self._project([p["cnn"] for p in rows])
        self.ref_brands = np.array([p["brand"] for p in rows])

    def _rank(self, query_profiles):
        S = self._empty(len(query_profiles))
        rows = [p for p in query_profiles if p.get("cnn") is not None]
        if not rows or len(self.ref_emb) == 0:
            return S
        q = self._project([p["cnn"] for p in rows])
        sim = q @ self.ref_emb.T
        idx = [i for i, p in enumerate(query_profiles) if p.get("cnn") is not None]
        for bi, b in enumerate(self.brands):
            cols = np.where(self.ref_brands == b)[0]
            if len(cols):
                S[idx, bi] = sim[:, cols].max(axis=1)
        return S


# --------------------------------------------------------------------------- #

def build_baselines(encoder: GlobalEncoder | None = None,
                    include: tuple = ("EMD", "HOG", "ORB", "VGG16", "ResNet50"),
                    triplet_head=None) -> list:
    """
    Instantiate the requested baselines, skipping any this build cannot provide.

    `encoder` is reused for ResNet50 so the backbone is loaded once; VGG16 needs
    its own. Anything that cannot be constructed (SIFT on a build without it) is
    reported and dropped rather than aborting a long run.
    """
    out = []
    for name in include:
        try:
            if name == "EMD":
                out.append(EMDBaseline())
            elif name == "HOG":
                out.append(HOGBaseline())
            elif name in ("ORB", "SIFT"):
                out.append(KeypointBaseline(kind=name))
            elif name == "ResNet50":
                out.append(CNNBaseline("resnet50", encoder=encoder))
            elif name == "VGG16":
                out.append(CNNBaseline("vgg16"))
            elif name == "Triplet":
                if triplet_head is None:
                    print(f"  skipping {name}: no trained head supplied")
                    continue
                out.append(TripletBaseline(triplet_head, encoder))
            else:
                print(f"  skipping unknown baseline {name!r}")
        except Exception as exc:
            print(f"  skipping {name}: {type(exc).__name__}: {exc}")
    return out
