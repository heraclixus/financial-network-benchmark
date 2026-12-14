"""What the label of a neighbor says about the label of a node. (DESIGN.md section 6, items 1 and 7)"""
from __future__ import annotations

import numpy as np


def undirected(edge_index: np.ndarray) -> np.ndarray:
    """Each linked pair once, self-links removed."""
    e = np.sort(np.asarray(edge_index, dtype=np.int64)[:, edge_index[0] != edge_index[1]], axis=0)
    return np.unique(e, axis=1)


def neighbor_labels(edge_index: np.ndarray, y: np.ndarray) -> dict:
    """Counts over the linked pairs whose two ends are labeled (y 1 or 0; -1 is unknown).

    p_given_1 and p_given_0 are the share of positives among the labeled neighbors of a positive and of a normal
    node, over edge ends. Adjusted homophily and label informativeness follow Platonov et al. (2023).
    """
    y = np.asarray(y).astype(np.int64)
    a, b = undirected(edge_index)
    both = (y[a] >= 0) & (y[b] >= 0)
    a, b = y[a[both]], y[b[both]]
    n11, n00, n10 = int((a & b).sum()), int(((a == 0) & (b == 0)).sum()), int((a != b).sum())
    ends1, ends0 = 2 * n11 + n10, 2 * n00 + n10
    out = {"pairs": n11 + n00 + n10, "pairs_11": n11, "pairs_10": n10, "pairs_00": n00,
           "p_given_1": n11 * 2 / ends1 if ends1 else None, "p_given_0": n10 / ends0 if ends0 else None,
           "adjusted_homophily": None, "label_informativeness": None}
    if ends1 and ends0:
        total = ends1 + ends0
        p = np.array([ends0, ends1]) / total
        joint = np.array([[2 * n00, n10], [n10, 2 * n11]]) / total
        expected = (p**2).sum()
        out["adjusted_homophily"] = float((np.trace(joint) - expected) / (1 - expected))
        seen = joint > 0
        entropy = -(p * np.log(p)).sum()
        mutual = (joint[seen] * np.log(joint[seen] / np.outer(p, p)[seen])).sum()
        out["label_informativeness"] = float(mutual / entropy)
    return out


def direction(edge_index: np.ndarray, y: np.ndarray) -> dict:
    """Distinct directed links between a positive and a normal node, each way. (item 2)"""
    e = np.unique(np.asarray(edge_index, dtype=np.int64), axis=1)
    a, b = np.asarray(y)[e]
    return {"positive_to_normal": int(((a == 1) & (b == 0)).sum()), "normal_to_positive": int(((a == 0) & (b == 1)).sum())}
