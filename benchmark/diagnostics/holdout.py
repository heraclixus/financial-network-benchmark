"""Does a score survive when whole entities, or the future, are held out? (DESIGN.md 5.2 and section 6, item 7)"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

from benchmark.metrics.ranking import evaluate


def neighbor_means(x: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Mean features of the linked nodes; `pairs` holds each undirected pair once. No neighbor gives zeros."""
    n = len(x)
    a, b = np.r_[pairs[0], pairs[1]], np.r_[pairs[1], pairs[0]]
    link = coo_matrix((np.ones(len(a), np.float32), (a, b)), shape=(n, n)).tocsr()
    degree = np.asarray(link.sum(axis=1)).ravel()
    return (link @ np.nan_to_num(x)) / np.maximum(degree, 1)[:, None]


def scored(y: np.ndarray, p: np.ndarray) -> dict:
    return {"test_nodes": len(y), "base_rate": float(y.mean()), **evaluate(y, p), "f1": float(f1_score(y, p > 0.5))}


def trees(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    return HistGradientBoostingClassifier(random_state=0).fit(x[train], y[train]).predict_proba(x[test])[:, 1]


def splits(y: np.ndarray, entity: np.ndarray, share: float, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Train and test masks over the labeled nodes: nodes drawn at random, and entities drawn at random."""
    rng = np.random.default_rng(seed)
    by_node, by_entity = rng.random(len(y)) < share, (rng.random(entity.max() + 1) < share)[entity]
    return {"random": ((y >= 0) & by_node, (y >= 0) & ~by_node),
            "entities held out": ((y >= 0) & by_entity, (y >= 0) & ~by_entity)}


def summary(rows: list[dict]) -> list[dict]:
    """Median, lowest and highest value over the seeds."""
    d = pd.DataFrame(rows)
    keys = [k for k in ("label", "split", "method") if k in d]
    out = []
    for k, g in d.groupby(keys, sort=False):
        v = g.drop(columns=keys).dropna(axis=1)  # a column only some methods have
        out.append({**dict(zip(keys, k)), "runs": len(g), **{c: [float(v[c].median()), float(v[c].min()), float(v[c].max())] for c in v}})
    return out
