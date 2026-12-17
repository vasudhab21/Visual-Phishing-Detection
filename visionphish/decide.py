"""
Stage 4 (fusion), Stage 5 (decision) and Stage 6 (explanation).

Fusion is deliberately low-capacity. A deep head would absorb the differences
between branches into its own parameters and the ablation results would then be
unattributable, so g(.) is logistic regression over the concatenated branch outputs.
"""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = ["d_global", "logo_sim", "emd_vs", "alpha_h", "css_sim",
                 "s_struct", "s_appear"]


# --------------------------------------------------------------------------- #
# Stage 4 — fusion, Eq. (13)
# --------------------------------------------------------------------------- #

class MaskedScaler:
    """
    Standardiser that treats NaN as 'channel unavailable', not as a value.

    Masked channels are imputed at the *training mean* after scaling, i.e. zero,
    which is the neutral point: a missing cue neither argues for nor against a match.
    An availability indicator is appended per maskable channel so the classifier can
    learn how much to trust a row with a missing channel.
    """

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X: np.ndarray):
        Xc = np.where(np.isinf(X), np.nan, X)
        # An ablation masks whole columns, so all-NaN slices are expected here.
        with np.errstate(invalid="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                self.mean_ = np.nanmean(Xc, axis=0)
                self.std_ = np.nanstd(Xc, axis=0)
        self.mean_ = np.nan_to_num(self.mean_, nan=0.0)
        self.std_ = np.where(np.isfinite(self.std_) & (self.std_ > 1e-8), self.std_, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.where(np.isinf(X), np.nan, X)
        avail = (~np.isnan(X)).astype(np.float32)
        Z = (X - self.mean_) / self.std_
        Z = np.nan_to_num(Z, nan=0.0)
        return np.hstack([Z, avail]).astype(np.float32)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class Fusion:
    """g(.) from Eq. (13): low-capacity by design."""

    def __init__(self, C: float = 1.0, seed: int = 0):
        from sklearn.linear_model import LogisticRegression
        self.scaler = MaskedScaler()
        self.clf = LogisticRegression(C=C, max_iter=2000, random_state=seed)
        self.fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        Z = self.scaler.fit_transform(X)
        self.clf.fit(Z, y)
        self.fitted = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("fusion not fitted")
        return self.clf.predict_proba(self.scaler.transform(X))[:, 1]

    def weights(self) -> dict:
        names = FEATURE_NAMES + [f"avail_{n}" for n in FEATURE_NAMES]
        return {n: float(round(float(w), 4))
                for n, w in zip(names, self.clf.coef_[0])}


# --------------------------------------------------------------------------- #
# Stage 5 — decision, Eq. (14)
# --------------------------------------------------------------------------- #

def calibrate_thresholds(scores: np.ndarray, brand_idx: np.ndarray,
                         labels: np.ndarray, n_brands: int,
                         target_fpr: float = 0.05) -> np.ndarray:
    """
    Per-brand threshold vector T, calibrated at a fixed false-positive rate.

    Brands differ in how visually distinctive they are, so one global threshold
    either floods a distinctive brand with false positives or silences a generic one.
    Brands with no negatives fall back to the global threshold.
    """
    T = np.full(n_brands, np.nan, dtype=np.float32)
    neg_all = scores[labels == 0]
    global_t = float(np.quantile(neg_all, 1 - target_fpr)) if len(neg_all) else 0.5

    for b in range(n_brands):
        m = (brand_idx == b) & (labels == 0)
        if m.sum() >= 20:
            T[b] = float(np.quantile(scores[m], 1 - target_fpr))
        else:
            T[b] = global_t
    return T


def domain_consistent(host: str, brand: str, brand_domains: dict):
    """
    Does the serving domain belong to the matched brand?

    Returns True, False, or **None when the brand has no known domains**. None is not
    the same as False: "Webmail Providers" is a generic label with no single owner, so
    treating its absence as a mismatch reported every page matched to it as phishing,
    unconditionally. An unknown mapping means the consistency check cannot run, and
    the caller must not infer an attack from it.
    """
    host = (host or "").lower().strip()
    if not host:
        return None
    doms = [d for d in brand_domains.get(brand, []) if d]
    if not doms:
        return None
    return any(host == d or host.endswith("." + d) for d in doms)


def decide(scores_per_brand: np.ndarray, T: np.ndarray, brands: list,
           hosts: list, brand_domains: dict, min_margin: float = 0.0) -> list:
    """
    Eq. (14) plus the domain check.

    The brand is chosen by **score**, the same quantity top-1 is measured on. An
    earlier version selected by `score - threshold`, which disagreed with the score
    ranking on 35% of queries and was 7.3 points less accurate, so the detection
    metrics were describing a different prediction from the identification metrics.
    Threshold comparison still happens — it decides whether the match is strong
    enough to act on — but it no longer reorders the candidates.

    `is_phish` requires the consistency check to have actually returned a mismatch.
    When the brand has no known domain the result is None and no attack is claimed.
    """
    out = []
    T = np.asarray(T, dtype=float)
    for i, row in enumerate(scores_per_brand):
        bi = int(np.argmax(row))                 # by score, matching top-1
        runner = float(np.sort(row)[-2]) if len(row) > 1 else 0.0
        sep = float(row[bi]) - runner
        flagged = bool(row[bi] - T[bi] >= 0 and sep >= min_margin)
        brand = brands[bi]
        consistent = domain_consistent(hosts[i], brand, brand_domains)
        out.append({
            "pred_brand": brand,
            "score": float(row[bi]),
            "threshold": float(T[bi]),
            "margin": float(row[bi] - T[bi]),
            "separation": sep,
            "flagged": flagged,
            "domain_consistent": consistent,
            # Only an explicit mismatch supports a phishing call. None means the
            # check could not run, which is not evidence either way.
            "is_phish": bool(flagged and consistent is False),
            "undetermined": consistent is None,
        })
    return out


# Stage 6 — explanation
# --------------------------------------------------------------------------- #

def deception_heatmap(comps: list, contributions: dict,
                      shape: tuple, blur: int = 61) -> np.ndarray:
    """
    Aggregate the per-region quantities the branches already produced.

    Nothing new is computed here: Branch B scored each component's appearance and
    Branch C ranked each component's prominence, so the heatmap is those same
    quantities normalised per source and painted back onto the page.
    """
    import cv2
    H, W = shape[:2]
    acc = np.zeros((H, W), dtype=np.float32)
    if not comps:
        return acc

    vals = np.array([contributions.get(c.key(), 0.0) for c in comps], dtype=np.float32)
    if vals.max() > vals.min():
        vals = (vals - vals.min()) / (vals.max() - vals.min())

    for c, v in zip(comps, vals):
        if v <= 0:
            continue
        x1, y1, x2, y2 = (int(round(t)) for t in c.box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)
        if x2 > x1 and y2 > y1:
            acc[y1:y2, x1:x2] += v

    if acc.max() > 0:
        acc /= acc.max()
    k = blur if blur % 2 == 1 else blur + 1
    return cv2.GaussianBlur(acc, (k, k), 0)


def overlay_heatmap(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45):
    import cv2
    hm = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return (rgb * (1 - alpha) + hm * alpha).astype(np.uint8)


class TreeFusion:
    """
    Higher-capacity g(.), for measuring what the linear head leaves behind.

    Measured on the eval half, the true brand is ranked first by at least one single
    channel on 71.9% of queries, while the linear fusion delivers 45.8%. The gap is
    not missing information, it is missing capacity: logistic regression has to pick
    one global weighting, and cannot express "trust logo_sim when a logo was actually
    found and matched strongly, otherwise fall back to d_global".

    Gradient-boosted trees express exactly that kind of conditional rule, and
    HistGradientBoostingClassifier consumes NaN directly — so masked channels need no
    imputation and the model can split on absence itself, which is closer to the
    intent of Eq. (11) than filling in a neutral value.

    This does NOT replace the linear head for the ablation. A high-capacity fusion
    absorbs branch differences into its own parameters and makes per-branch
    attribution unreliable, which is why the paper specifies a low-capacity g(.).
    Report both: the linear head for attribution, this one for achievable accuracy.
    """

    def __init__(self, seed: int = 0):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.clf = HistGradientBoostingClassifier(
            max_depth=3,                 # shallow: ~144 positives per fit
            max_iter=200,
            learning_rate=0.08,
            l2_regularization=1.0,
            min_samples_leaf=15,
            early_stopping=True,
            validation_fraction=0.15,
            class_weight="balanced",     # 1 positive against 23 negatives
            random_state=seed,
        )
        self.fitted = False
        self.cols_ = None
        self.const_ = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        Xc = np.where(np.isinf(X), np.nan, X)
        # An ablation masks whole branches, so some columns arrive entirely NaN.
        # The histogram binner cannot form bins from an all-missing feature and
        # fails with "window shape cannot be larger than input array shape", so
        # those columns are dropped. They carry no information either way.
        self.cols_ = np.where(~np.all(np.isnan(Xc), axis=0))[0]
        if self.cols_.size == 0:
            self.fitted = True
            self.const_ = float(y.mean())
            return self
        self.const_ = None
        self.clf.fit(Xc[:, self.cols_], y)
        self.fitted = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("fusion not fitted")
        if self.const_ is not None:
            return np.full(len(X), self.const_, dtype=float)
        Xc = np.where(np.isinf(X), np.nan, X)
        return self.clf.predict_proba(Xc[:, self.cols_])[:, 1]

    def weights(self) -> dict:
        # Trees have no coefficients; permutation importance would need a held-out
        # set, so attribution stays with the linear head by design.
        return {}
