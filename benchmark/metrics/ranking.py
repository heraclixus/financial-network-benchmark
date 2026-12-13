"""Ranking and alert-budget metrics. Higher score means more at risk."""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def top_share(y: np.ndarray, score: np.ndarray, share: float) -> tuple[float, float]:
    """Precision and recall among the ceil(share * n) highest scores. Ties are split in expectation."""
    y, score = np.asarray(y, float), np.asarray(score, float)
    k = math.ceil(share * len(y))
    cut = np.sort(score)[::-1][k - 1]
    above, tied = score > cut, score == cut
    hits = y[above].sum() + y[tied].mean() * (k - above.sum())
    return hits / k, hits / y.sum()


def evaluate(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    precision, recall = top_share(y, score, 0.01)
    return {
        "auroc": float(roc_auc_score(y, score)),
        "auprc": float(average_precision_score(y, score)),
        "precision_top1pct": float(precision),
        "recall_top1pct": float(recall),
    }
