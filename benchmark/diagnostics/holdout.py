"""Does a score survive when whole entities, or the future, are held out? (DESIGN.md 5.2 and section 6, item 7)"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score

from benchmark.metrics.ranking import evaluate


def neighbor_means(x: np.ndarray, links: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
    """Mean features of the linked nodes, for all nodes or for `rows`, along links in either direction.

    A link listed twice counts twice. Missing values are left out of a mean; no neighbor gives zeros.
    """
    n = len(x)
    a, b = np.r_[links[0], links[1]], np.r_[links[1], links[0]]
    link = coo_matrix((np.ones(len(a), np.float32), (a, b)), shape=(n, n)).tocsr()
    if rows is not None:
        link = link[rows]
    seen = np.isfinite(x)
    if seen.all():
        return (link @ x) / np.maximum(np.asarray(link.sum(axis=1)).ravel(), 1)[:, None]
    return (link @ np.where(seen, x, 0)) / np.maximum(link @ seen.astype(np.float32), 1)


def scored(y: np.ndarray, p: np.ndarray) -> dict:
    return {"test_nodes": len(y), "base_rate": float(y.mean()), **evaluate(y, p), "f1": float(f1_score(y, p > 0.5))}


def trees(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int = 0) -> np.ndarray:
    return HistGradientBoostingClassifier(random_state=seed).fit(x[train], y[train]).predict_proba(x[test])[:, 1]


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
