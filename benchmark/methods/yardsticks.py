"""The yardsticks of DESIGN.md 8: simple methods every other method is compared with. One configuration for all graphs.

- isolation forest on features and neighbors' mean features: the label-free reference, fixed before any result;
- random forest and XGBoost on the features; with the numbers of links; with the mean features one and two steps away
  (after RF-Graph and XGB-Graph of GADBench);
- logistic regression on the features;
- propagation of the revealed labels, which never looks at a feature.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark.diagnostics.holdout import neighbor_means
from benchmark.protocols.graphs import Graph

RESTART, STEPS = 0.15, 30


class Inputs:
    """What the methods see of a graph. Nothing here depends on a label."""

    def __init__(self, g: Graph):
        n = len(g.y)
        ways = [np.bincount(g.links[0], minlength=n), np.bincount(g.links[1], minlength=n)]
        links = np.column_stack(ways if g.directed else [ways[0] + ways[1]]).astype(np.float32)
        one = neighbor_means(g.x, g.links).astype(np.float32)
        two = neighbor_means(one, g.links).astype(np.float32)
        self.features = g.x.astype(np.float32)
        self.parts = {"features": [self.features], "links": [self.features, links], "graph": [self.features, links, one, two], "free": [self.features, one]}
        a, b = np.r_[g.links[0], g.links[1]], np.r_[g.links[1], g.links[0]]
        w = coo_matrix((np.ones(len(a), np.float32), (a, b)), shape=(n, n)).tocsr()
        self.walk: csr_matrix = diags(1 / np.maximum(np.asarray(w.sum(axis=1)).ravel(), 1)) @ w

    def rows(self, kind: str, at: np.ndarray) -> np.ndarray:
        return np.hstack([p[at] for p in self.parts[kind]])


def forest(seed: int, jobs: int):
    return RandomForestClassifier(300, random_state=seed, n_jobs=jobs)


def boosted(seed: int, jobs: int):
    from xgboost import XGBClassifier

    return XGBClassifier(random_state=seed, n_jobs=jobs)


def logistic(seed: int, jobs: int):
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(max_iter=1000))


LEARNERS = {
    "random forest": (forest, "features"), "random forest, links": (forest, "links"), "random forest, graph": (forest, "graph"),
    "xgboost": (boosted, "features"), "xgboost, links": (boosted, "links"), "xgboost, graph": (boosted, "graph"), "logistic": (logistic, "features"),
}
PROPAGATION, REFERENCE = "label propagation", "isolation forest"


def reference(inp: Inputs, at: np.ndarray, seed: int, jobs: int) -> np.ndarray:
    """Higher is more unusual. The direction is fixed: unusual means suspicious."""
    fill = SimpleImputer(strategy="median", keep_empty_features=True)
    x = fill.fit_transform(np.hstack(inp.parts["free"]))
    return -IsolationForest(random_state=seed, n_jobs=jobs).fit(x).score_samples(x[at])


def propagate(inp: Inputs, n: int, nodes: np.ndarray, label: np.ndarray, confirmed_normal: bool) -> np.ndarray:
    """Random walks that start again at a revealed label. The score is the share of fraud among the labels that reach a node,
    pulled to the overall share where little arrives; with fraud labels only, how much arrives."""
    start = np.zeros((n, 2), np.float32)
    start[nodes, label] = 1
    reach = start.copy()
    for _ in range(STEPS):
        reach = (1 - RESTART) * (inp.walk @ reach) + RESTART * start
    if not confirmed_normal:
        return reach[:, 1]
    prior, little = label.mean(), 1e-3
    return (reach[:, 1] + little * prior) / (reach.sum(axis=1) + little)


def learn(inp: Inputs, method: str, nodes: np.ndarray, label: np.ndarray, at: np.ndarray, seed: int, jobs: int) -> np.ndarray:
    make, kind = LEARNERS[method]
    return make(seed, jobs).fit(inp.rows(kind, nodes), label).predict_proba(inp.rows(kind, at))[:, 1]
