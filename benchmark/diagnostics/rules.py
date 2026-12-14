"""How far one column gets. (DESIGN.md section 6, item 8)"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def best_threshold(score: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """The best F1 of the rule `score >= t` over all t, and that t. Equal scores are never split."""
    order = np.argsort(-score, kind="stable")
    s, hits = score[order], np.cumsum(y[order])
    last = np.append(s[1:] != s[:-1], True)
    f1 = 2 * hits[last] / (np.arange(1, len(s) + 1)[last] + y.sum())
    best = int(np.argmax(f1))
    return float(f1[best]), float(s[last][best])


def single_columns(x: np.ndarray, y: np.ndarray, names) -> pd.DataFrame:
    """Every column of x as a score, in its better direction, best first.

    The direction and the threshold are read from the same labels, so this is what a one-line rule can reach and
    not a result. Missing values rank last in both directions.
    """
    y = np.asarray(y).astype(np.int64)
    rows = []
    for j, name in enumerate(names):
        v = np.asarray(x[:, j], dtype=np.float64)
        found = {}
        for sign, text in ((1, "high"), (-1, "low")):
            s = np.where(np.isfinite(v), sign * v, -np.inf)
            found[text] = (roc_auc_score(y, np.unique(s, return_inverse=True)[1]), *best_threshold(s, y), sign)
        side = max(found, key=lambda k: found[k][0])
        by_f1 = max(found, key=lambda k: found[k][1])
        rows.append({"column": str(name), "auroc": found[side][0], "positive_is": side,
                     "f1": found[by_f1][1], "f1_rule": f"{'>=' if by_f1 == 'high' else '<='} {found[by_f1][3] * found[by_f1][2]:.6g}"})
    return pd.DataFrame(rows).sort_values("auroc", ascending=False, ignore_index=True)
