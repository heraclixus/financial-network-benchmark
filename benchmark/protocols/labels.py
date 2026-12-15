"""Which nodes are tested, and which labels a method is given. (DESIGN.md 5.1, 5.2)

A budget is one of
- ("L0", 0): no labels;
- ("L1", share): a share of all labeled nodes of the dataset, drawn at random from the pool of the source;
- ("L1+", number): that many fraud labels and nothing else;
- ("L2", 0.6): 40% of the labeled nodes for training and 20% for validation, one grant. A method that tunes or stops early
  takes its validation nodes out of it.
Where the pool holds fewer, the budget is the pool, and the record says so.
"""
from __future__ import annotations

import numpy as np

from benchmark.protocols.graphs import Graph

Budget = tuple[str, float]
MAIN: tuple[Budget, ...] = (("L0", 0), ("L1", 0.01), ("L1", 0.05), ("L1", 0.2), ("L1+", 10), ("L1+", 50), ("L2", 0.6))
FINE: tuple[Budget, ...] = (("L1", 0.005), ("L1", 0.02), ("L1", 0.1), ("L1+", 5), ("L1+", 20), ("L1+", 100))


def owners_part(y: np.ndarray, owner: np.ndarray, nodes: np.ndarray, share: float, rng: np.random.Generator) -> np.ndarray:
    """Whole owners, until `share` of the nodes is reached, apart for owners with and without fraud. Returns a mask over all nodes."""
    out = np.zeros(len(y), bool)
    if share >= 1:
        return nodes.copy()
    names, at = np.unique(owner[nodes], return_inverse=True)
    size, bad = np.bincount(at), np.bincount(at, y[nodes]) > 0
    take = np.zeros(len(names), bool)
    for kind in (bad, ~bad):
        order = rng.permutation(np.flatnonzero(kind))
        before = np.r_[0, np.cumsum(size[order])[:-1]]
        take[order[before < share * size[kind].sum()]] = True
    out[np.flatnonzero(nodes)[take[at]]] = True
    return out


def test_nodes(g: Graph, draw: int = 0) -> np.ndarray:
    """Fixed once per graph, whatever the regime, source, method and draw; redrawn only where the graph asks for it."""
    rng = np.random.default_rng([2026, draw if g.redraw_test else 0])
    return owners_part(g.y, g.owner, (g.y >= 0) if g.after is None else g.after, g.test_share, rng)


def pool(g: Graph, source: str, test: np.ndarray) -> np.ndarray:
    """Labeled nodes a method may be told about."""
    if source in ("T", "T+d"):
        return (g.y >= 0) & (g.known <= g.split - (g.delay if source == "T+d" else 0)) & ~g.after
    of_test = np.zeros(g.owner.max() + 1, bool)
    of_test[g.owner[test]] = True
    out = (g.y >= 0) & ~of_test[g.owner]
    if source == "N":
        a, b = g.links
        out[a[test[b]]] = False
        out[b[test[a]]] = False
    return out


def reveal(g: Graph, source: str, budget: Budget, test: np.ndarray, draw: int) -> np.ndarray:
    """The nodes whose labels are revealed. The same for every method."""
    regime, size = budget
    if regime == "L0":
        return np.zeros(0, np.int64)
    rng = np.random.default_rng([draw, ("R", "N", "T", "T+d").index(source), ("L1", "L1+", "L2").index(regime), round(1000 * size)])
    may = np.flatnonzero(pool(g, source, test))
    if regime == "L1+":
        fraud = may[g.y[may] == 1]
        return np.sort(rng.choice(fraud, min(int(size), len(fraud)), replace=False))
    number = min(round(size * (g.y >= 0).sum()), len(may))
    for _ in range(1000):  # at least two of each class, or there is nothing to learn
        out = rng.choice(may, number, replace=False)
        if 2 <= g.y[out].sum() <= number - 2:
            return np.sort(out)
    raise ValueError(f"{g.name}, {source}, {budget}: {number} labels hardly ever hold two of each class")


def unconfirmed(g: Graph, source: str, test: np.ndarray, revealed: np.ndarray, draw: int, number: int = 10_000) -> np.ndarray:
    """Under L1+ no node is confirmed normal. A method that needs a second class gets these: a random sample of the other nodes
    that exist by then and are not tested, labeled or not, some of them undetected fraud."""
    may = ~test if source in ("R", "N") else (g.known <= g.split) & ~g.after
    may[revealed] = False
    may = np.flatnonzero(may)
    return np.sort(np.random.default_rng([draw, 9]).choice(may, min(number, len(may)), replace=False))
