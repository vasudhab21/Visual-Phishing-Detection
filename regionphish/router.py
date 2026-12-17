"""
Step 4 — the router that decides which clue to trust, and Step 5 — knowing when not to answer.

Router: a small gradient-boosted tree model over (channel scores, how each score compares with
the best brand's, which channels are available, page context). Trees can express rules such as
"no logo found, so lean on the text", which a single weighted sum cannot. A linear router is
kept for the ablation.

Abstention: two calibrated rules, both set on held-out known-brand queries.
  * selective  : lowest confidence threshold at which accepted answers are right >= 1-alpha
  * conformal  : prediction sets with >= 1-alpha coverage of the true brand
"""

from __future__ import annotations

import numpy as np


def make_rows(C: np.ndarray, ctx: np.ndarray, cols=None, linear: bool = False):
    """C: (n, B, K) channel tensor, ctx: (n, m). cols: channel indices to keep (others hidden)."""
    C = C.copy()
    if cols is not None:
        hide = [i for i in range(C.shape[2]) if i not in cols]
        C[:, :, hide] = np.nan
    avail = ~np.isnan(C)
    Cf = np.where(avail, C, 0.0)
    mx = np.where(avail, C, -np.inf).max(axis=1, keepdims=True)
    mx = np.where(np.isfinite(mx), mx, 0.0)
    rel = np.where(avail, C - mx, 0.0)
    parts = [Cf, rel, avail.astype(np.float32)]
    if not linear:
        parts.append(np.repeat(ctx[:, None, :], C.shape[1], axis=1))
    n, B = C.shape[:2]
    return np.concatenate(parts, axis=2).reshape(n * B, -1).astype(np.float32)


class Router:
    def __init__(self, kind: str = "gated", cols=None, seed: int = 0):
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        self.kind, self.cols = kind, cols
        self.clf = (HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.1,
                                                   l2_regularization=1.0, min_samples_leaf=20,
                                                   random_state=seed)
                    if kind == "gated" else
                    make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)))

    def fit(self, C, ctx, truth, weight=None):
        """weight: optional per-query weight (e.g. 1/group size, so a page copied 50 times
        counts as much as a unique page)."""
        n, B = C.shape[:2]
        y = np.zeros((n, B), np.int8)
        y[np.arange(n), truth] = 1
        X = make_rows(C, ctx, self.cols, self.kind == "linear")
        if weight is None:
            self.clf.fit(X, y.ravel())
        else:
            w = np.repeat(np.asarray(weight, np.float64), B)
            w = w * (len(w) / w.sum())
            step = self.clf.steps[-1][0] + "__sample_weight" if self.kind == "linear" else None
            self.clf.fit(X, y.ravel(), **({step: w} if step else {"sample_weight": w}))
        return self

    def score(self, C, ctx, normalize: bool = True):
        """-> (n, B). With normalize, each page's brand scores sum to 1, so the top score is a
        confidence relative to the other brands (the raw per-brand probabilities are
        independent yes/no answers and are poorly comparable across pages)."""
        n, B = C.shape[:2]
        if n == 0:
            return np.zeros((0, B))
        p = self.clf.predict_proba(make_rows(C, ctx, self.cols, self.kind == "linear"))[:, 1]
        p = p.reshape(n, B)
        if normalize:
            p = p / (p.sum(1, keepdims=True) + 1e-12)
        return p


def selective_threshold(P_cal, truth_cal, alpha: float = 0.1):
    """Lowest tau such that top-1 precision among cal queries with p_top >= tau is >= 1-alpha."""
    top = P_cal.argmax(1)
    p = P_cal.max(1)
    ok = (top == truth_cal)
    order = np.argsort(-p)
    cum = np.cumsum(ok[order]) / (np.arange(len(p)) + 1)
    good = np.where(cum >= 1 - alpha)[0]
    if len(good):
        return float(p[order][good.max()])
    # target accuracy never reached: fall back to the most precise threshold that still
    # accepts at least 10% of pages (reported as a fallback in the results)
    lo = max(0, int(np.ceil(0.10 * len(p))) - 1)
    j = lo + int(np.argmax(cum[lo:]))
    return -float(p[order][j])                 # negative = fallback marker


def conformal_threshold(P_cal, truth_cal, alpha: float = 0.1):
    """Split-conformal: include brand b in the set when p_b >= tau (coverage >= 1-alpha)."""
    pt = np.sort(P_cal[np.arange(len(truth_cal)), truth_cal])
    k = int(np.floor(alpha * (len(pt) + 1)))
    return float("-inf") if k < 1 else float(pt[k - 1])