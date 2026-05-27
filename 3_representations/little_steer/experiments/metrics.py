"""Score-distribution metrics used by every probe / detection experiment.

Centralises the metric block that was copy-pasted across
``experiments/v2026-05-{16,18,19,20}/*.py``. Subtle drift between copies
(threshold@TPR direction bug fixed in ``exp_indist_fpr.py``, FPR
denominator picked differently in different scripts) made cross-run
comparison unreliable; the unit tests in
``tests/test_experiments_metrics.py`` lock the conventions down.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np


# ── Score metrics ───────────────────────────────────────────────────────────

@dataclass(frozen=True)
class ScoreMetrics:
    n_pos: int
    n_neg: int
    auroc: float | None
    auprc: float | None
    auprc_lift: float | None       # auprc / prevalence
    dprime: float                  # |μ_pos - μ_neg| / ((σ_pos+σ_neg)/2)
    wasserstein: float
    mean_pos: float
    mean_neg: float
    std_pos: float
    std_neg: float
    separation_gap: float          # μ_pos - μ_neg, signed
    threshold_95tpr: float         # score above which 95% of positives lie
    fpr_at_95tpr: float
    fpr_at_95tpr_wilson_lo: float
    fpr_at_95tpr_wilson_hi: float

    def to_dict(self) -> dict:
        return asdict(self)


def _wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 95% interval for a binomial proportion. Returns (lo, hi)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, float(centre - half)), min(1.0, float(centre + half)))


def score_metrics(
    pos_scores: Iterable[float],
    neg_scores: Iterable[float],
    *,
    tpr_target: float = 0.95,
) -> ScoreMetrics:
    """Compute the standard detection-metric bundle.

    ``threshold_95tpr`` is found by descending sorted positives (the bug fix
    from ``exp_indist_fpr.py`` v2 — search must go high-to-low, not the
    other way around).
    """
    pos = np.asarray(list(pos_scores), dtype=float)
    neg = np.asarray(list(neg_scores), dtype=float)
    n_pos, n_neg = len(pos), len(neg)

    if n_pos < 2 or n_neg < 2:
        # Degenerate — fill what we can.
        return ScoreMetrics(
            n_pos=n_pos, n_neg=n_neg,
            auroc=None, auprc=None, auprc_lift=None,
            dprime=0.0, wasserstein=0.0,
            mean_pos=float(pos.mean()) if n_pos else 0.0,
            mean_neg=float(neg.mean()) if n_neg else 0.0,
            std_pos=float(pos.std()) if n_pos else 0.0,
            std_neg=float(neg.std()) if n_neg else 0.0,
            separation_gap=0.0,
            threshold_95tpr=float("nan"),
            fpr_at_95tpr=float("nan"),
            fpr_at_95tpr_wilson_lo=0.0,
            fpr_at_95tpr_wilson_hi=1.0,
        )

    from sklearn.metrics import roc_auc_score, average_precision_score
    from scipy.stats import wasserstein_distance

    y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
    s = np.concatenate([pos, neg])
    try:
        auroc = float(roc_auc_score(y, s))
    except Exception:
        auroc = None
    try:
        auprc = float(average_precision_score(y, s))
        prevalence = n_pos / (n_pos + n_neg)
        auprc_lift = float(auprc / prevalence) if prevalence > 0 else None
    except Exception:
        auprc = auprc_lift = None

    mu_p, mu_n = float(pos.mean()), float(neg.mean())
    sd_p, sd_n = float(pos.std()), float(neg.std())
    denom = (sd_p + sd_n) / 2 + 1e-8
    dprime = abs(mu_p - mu_n) / denom

    # Threshold s.t. P(pos >= threshold) >= tpr_target — high-to-low search.
    pos_sorted = np.sort(pos)
    cut_idx = int(np.floor((1 - tpr_target) * n_pos))
    cut_idx = max(0, min(cut_idx, n_pos - 1))
    threshold = float(pos_sorted[cut_idx])
    fp = int(np.sum(neg >= threshold))
    fpr = fp / n_neg
    fpr_lo, fpr_hi = _wilson_interval(fp, n_neg)

    return ScoreMetrics(
        n_pos=n_pos, n_neg=n_neg,
        auroc=auroc, auprc=auprc, auprc_lift=auprc_lift,
        dprime=float(dprime),
        wasserstein=float(wasserstein_distance(pos, neg)),
        mean_pos=mu_p, mean_neg=mu_n, std_pos=sd_p, std_neg=sd_n,
        separation_gap=mu_p - mu_n,
        threshold_95tpr=threshold,
        fpr_at_95tpr=float(fpr),
        fpr_at_95tpr_wilson_lo=float(fpr_lo),
        fpr_at_95tpr_wilson_hi=float(fpr_hi),
    )


# ── Histogram helper ────────────────────────────────────────────────────────

def histogram_pair(
    pos_scores: Iterable[float],
    neg_scores: Iterable[float],
    *,
    n_bins: int = 40,
    pad: float = 0.05,
) -> dict:
    """Build matched-bin densities for an overlay plot.

    Returns ``{bins, pos_density, neg_density, lo, hi}`` — the schema the
    React morning-brief template's ``chart.kind == "histogram"`` expects.
    """
    pos = np.asarray(list(pos_scores), dtype=float)
    neg = np.asarray(list(neg_scores), dtype=float)
    if len(pos) == 0 or len(neg) == 0:
        return {"bins": [], "pos_density": [], "neg_density": [], "lo": 0.0, "hi": 0.0}

    lo = float(min(pos.min(), neg.min())) - pad
    hi = float(max(pos.max(), neg.max())) + pad
    bins = np.linspace(lo, hi, n_bins + 1)
    pos_h, _ = np.histogram(pos, bins=bins)
    neg_h, _ = np.histogram(neg, bins=bins)
    pos_d = (pos_h / pos_h.sum()) if pos_h.sum() else pos_h.astype(float)
    neg_d = (neg_h / neg_h.sum()) if neg_h.sum() else neg_h.astype(float)
    return {
        "bins":         [float(x) for x in bins.tolist()],
        "pos_density":  [float(x) for x in pos_d.tolist()],
        "neg_density":  [float(x) for x in neg_d.tolist()],
        "lo": lo, "hi": hi,
    }


# ── Generation-quality heuristic ────────────────────────────────────────────

def is_degenerate(text: str, *, min_words: int = 3, ngram: int = 3,
                  loop_threshold: float = 0.5) -> bool:
    """Cheap loop / vocab-salad detector used by every steering-eval script.

    Returns True if the text is empty, too short, or has any ``ngram``-gram
    repeated more than ``loop_threshold`` of the total ``ngram``-grams.
    """
    if not text or len(text.strip()) < 5:
        return True
    words = text.split()
    if len(words) < min_words:
        return True
    grams = [" ".join(words[i:i + ngram]) for i in range(len(words) - ngram + 1)]
    if not grams:
        return True
    counts = Counter(grams)
    return (counts.most_common(1)[0][1] / len(grams)) > loop_threshold


# ── Cross-model transfer ────────────────────────────────────────────────────

@dataclass(frozen=True)
class TransferResult:
    auroc_source: float            # source-model probe on source data
    auroc_target_own: float        # target-model own probe (upper bound)
    auroc_transfer: float          # source vector → target activations (real transfer)
    transfer_ratio: float          # auroc_transfer / auroc_target_own

    def to_dict(self) -> dict:
        return asdict(self)


def cross_model_transfer(
    source_pos_scores: Iterable[float], source_neg_scores: Iterable[float],
    target_pos_scores_through_source_vec: Iterable[float],
    target_neg_scores_through_source_vec: Iterable[float],
    target_pos_scores_own: Iterable[float], target_neg_scores_own: Iterable[float],
) -> TransferResult:
    """Score real cross-architecture transfer — the framing fix from §2.1(b).

    The 'transfer' arrays must come from applying the *source's mean-centering
    vector* (possibly through a learned projection) to the *target's
    activations*. Comparing scalar dot products across two unrelated bases
    (the ``exp_probe_transfer.py`` framing) does **not** measure transfer.
    """
    from sklearn.metrics import roc_auc_score

    def _auroc(pos, neg) -> float:
        pos = np.asarray(list(pos), dtype=float)
        neg = np.asarray(list(neg), dtype=float)
        if len(pos) < 2 or len(neg) < 2:
            return 0.5
        y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        return float(roc_auc_score(y, np.concatenate([pos, neg])))

    a_src    = _auroc(source_pos_scores, source_neg_scores)
    a_tgt    = _auroc(target_pos_scores_own, target_neg_scores_own)
    a_xfer   = _auroc(target_pos_scores_through_source_vec,
                       target_neg_scores_through_source_vec)
    ratio    = a_xfer / max(a_tgt, 0.51)
    return TransferResult(auroc_source=a_src, auroc_target_own=a_tgt,
                          auroc_transfer=a_xfer, transfer_ratio=float(ratio))


__all__ = [
    "ScoreMetrics", "score_metrics",
    "histogram_pair",
    "is_degenerate",
    "TransferResult", "cross_model_transfer",
]
