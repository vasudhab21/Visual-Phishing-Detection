"""
Evaluation metrics for brand identification, phishing detection and open-set
rejection.

Two separate tasks, reported separately
---------------------------------------
Conflating them is the most common way these systems get overstated, and the
README already flags it: with no legitimate pages in the corpus, every
"negative" is a wrong-brand phishing page, so a flag rate is not a
false-positive rate.

  * **Identification** -- given a page, which brand does it imitate? Measured by
    top-k. Needs no benign data.
  * **Detection** -- is this page phishing? Measured by precision, recall, F1,
    ROC. Needs legitimate pages as true negatives, or it is not measurable.
  * **Open-set rejection** -- is the brand on this page in the reference list at
    all? Measured by rejection rate and known/unknown AUROC. Needs pages whose
    brands are deliberately held out.

`detection_metrics` refuses to return a false-positive rate when no true
negatives were supplied, rather than returning a misleading one.

Uncertainty is not optional here
--------------------------------
At roughly 144 evaluation queries per seed the standard error on an accuracy is
about 4 points, which is wider than most of the differences being reported. So
every headline number carries a bootstrap confidence interval, and
configurations are compared with a paired test on identical splits rather than
by subtracting two means.
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- #
# Identification
# --------------------------------------------------------------------------- #


def topk_accuracy(scores: np.ndarray, truth: np.ndarray, k: int = 1) -> float:
    """
    Fraction of queries whose true brand is among the k highest-scoring.

    `scores` is (n_queries, n_brands), higher is better. Rows that are entirely
    non-finite (every method failed on that page) count as misses rather than
    being dropped, since silently discarding failures flatters a method that
    fails often.
    """
    if len(truth) == 0:
        return float("nan")
    S = np.where(np.isfinite(scores), scores, -np.inf)
    k = min(k, S.shape[1])
    # argpartition is O(n); ties broken arbitrarily but consistently
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    hit = np.any(idx == truth[:, None], axis=1)
    dead = ~np.isfinite(S).any(axis=1)
    hit = hit & ~dead
    return float(np.mean(hit))


def identification_metrics(scores: np.ndarray, truth: np.ndarray,
                           ks: tuple = (1, 3, 5)) -> dict:
    """Top-k at several k, plus mean reciprocal rank and the chance baseline."""
    S = np.where(np.isfinite(scores), scores, -np.inf)
    out = {f"top{k}": topk_accuracy(S, truth, k) for k in ks}

    # Mean reciprocal rank: sensitive to movement that top-1 cannot see, which
    # matters when differences are small relative to the standard error.
    order = np.argsort(-S, axis=1)
    ranks = np.argmax(order == truth[:, None], axis=1) + 1
    out["mrr"] = float(np.mean(1.0 / ranks))
    out["median_rank"] = float(np.median(ranks))
    out["chance_top1"] = 1.0 / S.shape[1] if S.shape[1] else float("nan")
    out["n_queries"] = int(len(truth))
    return out


def per_brand_accuracy(scores: np.ndarray, truth: np.ndarray,
                       brands: list) -> dict:
    """Top-1 per brand. Exposes the brand-difficulty confound in held-out splits."""
    S = np.where(np.isfinite(scores), scores, -np.inf)
    pred = np.argmax(S, axis=1)
    out = {}
    for bi, b in enumerate(brands):
        m = truth == bi
        if m.any():
            out[b] = {"top1": float(np.mean(pred[m] == bi)), "n": int(m.sum())}
    return out


def confusion_pairs(scores: np.ndarray, truth: np.ndarray, brands: list,
                    top: int = 10) -> list:
    """Most frequent (true, predicted) confusions. Useful for the error analysis."""
    pred = np.argmax(np.where(np.isfinite(scores), scores, -np.inf), axis=1)
    from collections import Counter
    c = Counter((int(t), int(p)) for t, p in zip(truth, pred) if t != p)
    return [{"true": brands[t], "predicted": brands[p], "count": n}
            for (t, p), n in c.most_common(top)]


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #

def roc_curve(y: np.ndarray, s: np.ndarray) -> tuple:
    """
    ROC without sklearn, so the metric is readable and has no hidden tie policy.

    Returns (fpr, tpr, thresholds), each ascending in fpr. Ties are handled by
    grouping equal scores into one operating point, which is the conservative
    choice -- treating tied positives and negatives as separable would inflate
    AUC for a method that assigns many identical scores.
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    if len(y) == 0 or y.sum() == 0 or (1 - y).sum() == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([np.inf, -np.inf])

    order = np.argsort(-s, kind="mergesort")
    s, y = s[order], y[order]
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(y) - 1]

    tp = np.cumsum(y)[idx]
    fp = np.cumsum(1 - y)[idx]
    tpr = np.r_[0.0, tp / tp[-1]]
    fpr = np.r_[0.0, fp / fp[-1]]
    thr = np.r_[np.inf, s[idx]]
    return fpr, tpr, thr


def auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Trapezoidal area. Inputs must be ascending in fpr."""
    return float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") \
        else float(np.trapz(tpr, fpr))


def tpr_at_fpr(y: np.ndarray, s: np.ndarray, target: float = 1e-3) -> float:
    """
    True-positive rate at a fixed false-positive rate.

    The operating point that matters in deployment: a detector scanning live
    traffic is budgeted by how many legitimate pages it may flag, not by its
    best F1. Returns the TPR at the largest FPR not exceeding `target`.

    With few negatives this is badly resolved -- at 500 benign pages the finest
    measurable FPR is 0.002, so a 1e-3 figure is an extrapolation. Callers
    should report `n_negatives` alongside it.
    """
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= target + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0


def detection_metrics(y: np.ndarray, s: np.ndarray,
                      threshold: float | None = None,
                      fpr_targets: tuple = (1e-3, 1e-2, 5e-2)) -> dict:
    """
    Precision, recall, F1, AUC and TPR at fixed FPR for the phishing/benign call.

    `y` is 1 for phishing, 0 for legitimate. If no zeros are present, the
    threshold-based rates are returned as NaN and `has_true_negatives` is False:
    without legitimate pages there is no false-positive rate to report, and
    returning one computed against wrong-brand phishing pages would be the exact
    overstatement this module exists to prevent.
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=np.float64)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())

    out = {"n_positives": n_pos, "n_negatives": n_neg,
           "has_true_negatives": n_neg > 0}

    if n_neg == 0 or n_pos == 0:
        out.update({k: float("nan") for k in
                    ("precision", "recall", "f1", "fpr", "auc", "accuracy")})
        out["note"] = ("no true negatives supplied -- detection is not measurable; "
                       "report identification metrics instead")
        return out

    fpr, tpr, thr = roc_curve(y, s)
    out["auc"] = auc(fpr, tpr)
    for t in fpr_targets:
        out[f"tpr_at_fpr_{t:g}"] = tpr_at_fpr(y, s, t)

    if threshold is None:
        # Youden's J: the point maximising tpr - fpr. Reported as a reference
        # operating point, not as a tuned result -- it is chosen on the same
        # data it is evaluated on and is therefore optimistic.
        j = np.argmax(tpr - fpr)
        threshold = float(thr[j])
        out["threshold_rule"] = "youden_j_in_sample"
    else:
        out["threshold_rule"] = "supplied"
    out["threshold"] = float(threshold)

    pred = (s >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out.update({
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": prec, "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "accuracy": (tp + tn) / len(y),
    })
    return out


# --------------------------------------------------------------------------- #
# Open-set rejection
# --------------------------------------------------------------------------- #

def openset_metrics(known_scores: np.ndarray, unknown_scores: np.ndarray,
                    threshold: float | None = None) -> dict:
    """
    How well the system distinguishes "a brand I protect" from "not in my list".

    `known_scores` are best-brand scores for queries whose brand IS in the
    reference list; `unknown_scores` are the same statistic for queries whose
    brand deliberately is not. A closed-set system has no way to tell these
    apart and scores AUROC ~0.5 here, which is the quantitative form of the
    complaint that an unlisted brand gets confidently mapped to a listed one.
    """
    k = np.asarray(known_scores, dtype=np.float64)
    u = np.asarray(unknown_scores, dtype=np.float64)
    k, u = k[np.isfinite(k)], u[np.isfinite(u)]
    if len(k) == 0 or len(u) == 0:
        return {"auroc": float("nan"), "n_known": len(k), "n_unknown": len(u),
                "note": "need both known and unknown queries"}

    y = np.r_[np.ones(len(k)), np.zeros(len(u))]
    s = np.r_[k, u]
    fpr, tpr, thr = roc_curve(y, s)
    out = {"auroc": auc(fpr, tpr), "n_known": int(len(k)),
           "n_unknown": int(len(u)),
           "known_median": float(np.median(k)),
           "unknown_median": float(np.median(u))}

    if threshold is not None:
        out["threshold"] = float(threshold)
        out["unknown_rejection_rate"] = float(np.mean(u < threshold))
        out["known_acceptance_rate"] = float(np.mean(k >= threshold))
    return out


# --------------------------------------------------------------------------- #
# Uncertainty
# --------------------------------------------------------------------------- #

def bootstrap_ci(values: np.ndarray, statistic=np.mean, n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> tuple:
    """
    Percentile bootstrap interval over per-query outcomes.

    `values` is the per-query quantity (e.g. a 0/1 correctness vector), not a
    summary. Resampling queries is what makes the interval reflect the sample
    size that actually limits these results.
    """
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    rs = np.random.RandomState(seed)
    idx = rs.randint(0, len(v), size=(n_boot, len(v)))
    stats = statistic(v[idx], axis=1)
    lo = float(np.percentile(stats, 100 * alpha / 2))
    hi = float(np.percentile(stats, 100 * (1 - alpha / 2)))
    return lo, hi


def correctness_vector(scores: np.ndarray, truth: np.ndarray, k: int = 1):
    """Per-query 0/1 top-k correctness, the input `bootstrap_ci` wants."""
    S = np.where(np.isfinite(scores), scores, -np.inf)
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    return np.any(idx == truth[:, None], axis=1).astype(np.float64)


def paired_test(a: np.ndarray, b: np.ndarray, n_perm: int = 10000,
                seed: int = 0) -> dict:
    """
    Exact-ish paired permutation test on per-query outcomes.

    Two configurations evaluated on the *same* queries are paired, and pairing
    cancels query difficulty -- which on this data is the dominant source of
    variance. A permutation test is used rather than a t-test because the
    per-query quantity is binary and the sample is small.

    Returns the mean difference (a - b), a two-sided p-value, and McNemar
    counts, which are the interpretable form for binary outcomes.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError(f"paired test needs equal lengths, got {len(a)}, {len(b)}")
    d = a - b
    obs = float(np.mean(d))

    rs = np.random.RandomState(seed)
    signs = rs.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(axis=1)
    p = float((np.abs(null) >= abs(obs) - 1e-12).mean())

    only_a = int(((a > b)).sum())
    only_b = int(((b > a)).sum())
    return {"mean_difference": obs, "p_value": p,
            "a_better": only_a, "b_better": only_b, "tied": int((a == b).sum()),
            "n": int(len(d))}


# --------------------------------------------------------------------------- #

def summarise(scores: np.ndarray, truth: np.ndarray, brands: list,
              seconds_per_page: float = float("nan"),
              name: str = "", note: str = "") -> dict:
    """One method's full identification report, with intervals."""
    out = {"name": name, "note": note,
           "seconds_per_page": float(seconds_per_page)}
    out.update(identification_metrics(scores, truth))
    for k in (1, 5):
        c = correctness_vector(scores, truth, k)
        lo, hi = bootstrap_ci(c)
        out[f"top{k}_ci95"] = [lo, hi]
    out["per_brand"] = per_brand_accuracy(scores, truth, brands)
    out["top_confusions"] = confusion_pairs(scores, truth, brands)
    return out
