"""Who stands behind a node. (DESIGN.md section 6, item 7)

In Bitcoin, the input addresses of one transaction are normally controlled by one party. Joining them gives wallets,
the unit in which services are named and labeled. Shared transactions (CoinJoin) can join strangers, and wallets
stay split when the joining transaction is not in the data, so the number of wallets is an upper estimate.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def verify(path: Path, sha256: str) -> Path:
    with open(path, "rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if found != sha256:
        raise ValueError(f"{path} is not the file the numbers were made with: sha256 {found}")
    return path


def joined(node: np.ndarray, via: np.ndarray, n: int) -> np.ndarray:
    """Group id of each of n nodes, where two nodes that share a `via` are in one group."""
    via = np.unique(via, return_inverse=True)[1]
    size = n + (via.max() + 1 if len(via) else 0)
    link = coo_matrix((np.ones(len(node), bool), (node, n + via)), shape=(size, size))
    return np.unique(connected_components(link, directed=False)[1][:n], return_inverse=True)[1]


def rebuild_transactions(edge_index: np.ndarray, shape: np.ndarray, amount_in: np.ndarray, amount_out: np.ndarray) -> np.ndarray:
    """Transaction id of each row, for files that store a transaction as its inputs times its outputs.

    Rows of one transaction are adjacent and agree in `shape` (number of inputs, number of outputs, time). Within
    such a run, rows that share an input (address, amount) or an output belong to one transaction.
    """
    run = np.cumsum(np.r_[True, (np.diff(shape, axis=0) != 0).any(axis=1)])
    d = pd.DataFrame({"run": run, "a": edge_index[0], "in": amount_in, "b": edge_index[1], "out": amount_out})
    source = d.groupby(["run", "a", "in"], sort=False).ngroup().to_numpy()
    target = d.groupby(["run", "b", "out"], sort=False).ngroup().to_numpy()
    return joined(source, target, source.max() + 1)[source]


def lookup(node: np.ndarray, group: np.ndarray, y: np.ndarray, known: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rule "copy the label of a known member of the same group", without a model.

    A node's score is the highest share of positives among the known labels of its groups, or the base rate of the
    known labels if its groups hold none. Returns the scores and which nodes were reached.
    """
    group = np.unique(group, return_inverse=True)[1]
    use = known[node]
    seen = np.bincount(group[use], minlength=group.max() + 1)
    hits = np.bincount(group[use], weights=y[node[use]], minlength=len(seen))
    score = np.full(len(y), -1.0)
    ok = seen[group] > 0
    np.maximum.at(score, node[ok], (hits / np.maximum(seen, 1))[group[ok]])
    reached = score >= 0
    return np.where(reached, score, y[known].mean()), reached


def concentration(entity: np.ndarray, y: np.ndarray) -> dict:
    """How many entities own the labels, and whether any entity carries both labels."""
    out = {}
    for v, name in ((1, "positive"), (0, "normal")):
        c = np.sort(np.unique(entity[y == v], return_counts=True)[1])[::-1]
        out[name] = {"nodes": int(c.sum()), "entities": len(c), "largest": c[:10].tolist(), "share_of_10_largest": float(c[:10].sum() / c.sum())}
    g = pd.DataFrame({"e": entity[y >= 0], "y": y[y >= 0]}).groupby("e").y.agg(["min", "max", "size"])
    several = g[g["size"] > 1]
    out["entities_with_several_labels"] = len(several)
    out["of_them_mixed"] = int((several["min"] != several["max"]).sum())
    return out
