"""Ranking and alert-budget metrics. Higher score means more at risk."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def top_share(y: np.ndarray, score: np.ndarray, share: float) -> tuple[float, float]:
    """Precision and recall among the ceil(share * n) highest scores. Ties are split in expectation."""
    y, score = np.asarray(y, float), np.asarray(score, float)
    k = math.ceil(share * len(y))
    cut = np.sort(score)[::-1][k - 1]
    above, tied = score > cut, score == cut
    hits = y[above].sum() + y[tied].mean() * (k - above.sum())
    return hits / k, hits / y.sum()


def recall_at_fpr(y: np.ndarray, score: np.ndarray, rate: float = 0.01) -> float:
    """Share of the fraud found when `rate` of the normal nodes are flagged. Between two thresholds the share is interpolated."""
    fpr, tpr, _ = roc_curve(y, score)
    return float(np.interp(rate, fpr, tpr))


def evaluate(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    precision, recall = top_share(y, score, 0.01)
    return {
        "auroc": float(roc_auc_score(y, score)),
        "auprc": float(average_precision_score(y, score)),
        "precision_top1pct": float(precision),
        "recall_top1pct": float(recall),
    }


def evaluate_all(y: np.ndarray, score: np.ndarray, owner: np.ndarray, background: np.ndarray | None = None, weight: float = 1.0) -> dict[str, float]:
    """Every metric of DESIGN.md 5.3. `background` are scores of unlabeled nodes, each standing for `weight` of them."""
    out = evaluate(y, score) | {"recall_at_1pct_fpr": recall_at_fpr(y, score), "recall_top1pct_ceiling": min(1.0, math.ceil(0.01 * len(y)) / float(y.sum()))}
    if len(y) >= 20_000:  # the top 0.1% then holds at least 20 nodes
        out["precision_top01pct"], out["recall_top01pct"] = map(float, top_share(y, score, 0.001))
    once = np.unique(owner, return_inverse=True)[1]
    if once.max() + 1 < len(y):
        w = 1 / np.bincount(once)[once]
        out |= {"auroc_by_owner": float(roc_auc_score(y, score, sample_weight=w)), "auprc_by_owner": float(average_precision_score(y, score, sample_weight=w))}
    if background is not None and len(background):
        s, w = np.r_[score, background], np.r_[np.ones(len(score)), np.full(len(background), weight)]
        order = np.argsort(-s, kind="stable")
        top = order[np.cumsum(w[order]) <= max(0.01 * w.sum(), w[order[0]])]
        out["unlabeled_in_top1pct"] = float(w[top[top >= len(score)]].sum() / w[top].sum())
    return out
