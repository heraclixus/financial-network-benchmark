"""Run the yardsticks on one core graph.

    python -m benchmark.run <graph> [<file or folder>]         writes results/yardsticks/<graph>.jsonl, one line per cell

A cell is a source of labels, a budget and a method. Its line holds every metric of every draw, the number of revealed labels and the time
taken. BUDGETS=fine adds the finer grid of 5.1. WORKERS cells run at once with THREADS threads each.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from benchmark.methods.yardsticks import LEARNERS, PROPAGATION, REFERENCE, Inputs, learn, propagate, reference
from benchmark.metrics.ranking import evaluate_all
from benchmark.protocols.graphs import CORE, Graph
from benchmark.protocols.labels import FINE, MAIN, Budget, reveal, test_nodes, unconfirmed

WORKERS, THREADS = int(os.environ.get("WORKERS", 4)), int(os.environ.get("THREADS", 4))
QUEUE = 50_000  # unlabeled nodes scored beside the test nodes
CONTROL = ("L1", 0.05)  # source N is run at this budget only


def versions() -> dict[str, str]:
    from importlib.metadata import version

    return {"python": platform.python_version(), **{p: version(p) for p in ("numpy", "scikit-learn", "xgboost")}}


def cells(g: Graph, fine: bool) -> list[tuple[str, Budget, str]]:
    out = [("none", ("L0", 0), REFERENCE)]
    for source in g.sources:
        for budget in MAIN[1:] + (FINE if fine else ()):
            if source != "N" or budget == CONTROL:
                out += [(source, budget, m) for m in (*LEARNERS, PROPAGATION)]
    return out


def one(g: Graph, inp: Inputs, cell: tuple[str, Budget, str], draw: int) -> dict:
    source, budget, method = cell
    test = test_nodes(g, draw)
    nodes = reveal(g, source, budget, test, draw) if method != REFERENCE else np.zeros(0, np.int64)
    queue = np.zeros(0, np.int64) if g.background is None else np.flatnonzero(g.background)
    weight = max(len(queue) / QUEUE, 1)
    queue = np.random.default_rng(1).choice(queue, min(QUEUE, len(queue)), replace=False)
    tested = np.flatnonzero(test)
    at, label, begin = np.r_[tested, queue], g.y[nodes], time.time()
    if method == REFERENCE:
        score = reference(inp, at, draw, THREADS)
    elif method == PROPAGATION:
        score = propagate(inp, len(g.y), nodes, label, budget[0] != "L1+")[at]
    else:
        train = nodes
        if budget[0] == "L1+":
            others = unconfirmed(g, source, test, nodes, draw)
            train, label = np.r_[nodes, others], np.r_[label, np.zeros(len(others), label.dtype)]
        score = learn(inp, method, train, label, at, draw, THREADS)
    seconds, k = time.time() - begin, len(tested)
    out = {"draw": draw, "revealed": len(nodes), "revealed_fraud": int(g.y[nodes].sum()), "test": k, "test_fraud": int(g.y[tested].sum()), "seconds": round(seconds, 2),
           **evaluate_all(g.y[tested], score[:k], g.owner[tested], score[k:], weight)}
    for name, mask in g.subsets.items():
        part = mask[tested]
        out[name] = evaluate_all(g.y[tested][part], score[:k][part], g.owner[tested][part])
    return out


def main(graph: str, *source: str) -> None:
    g = CORE[graph](*source)
    inp, todo, made = Inputs(g), cells(g, os.environ.get("BUDGETS") == "fine"), versions()
    print(f"{graph}: {len(g.y)} nodes, {(g.y >= 0).sum()} labeled, {len(todo)} cells of {g.draws} draws", file=sys.stderr, flush=True)
    out = Path("results/yardsticks") / f"{graph}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    with ThreadPoolExecutor(WORKERS) as threads, open(part, "w") as f:
        for i, cell in enumerate(todo):
            draws = list(threads.map(lambda d: one(g, inp, cell, d), range(g.draws)))
            keys = {k: [d.get(k) for d in draws] for k in draws[0]}
            f.write(json.dumps({"graph": graph, "source": cell[0], "regime": cell[1][0], "budget": cell[1][1], "method": cell[2], "versions": made, **keys}, allow_nan=False) + "\n")
            f.flush()
            print(f"{i + 1}/{len(todo)} {cell[0]} {cell[1]} {cell[2]}: AUPRC {np.median(keys['auprc']):.3f}, {np.median(keys['seconds']):.1f} s", file=sys.stderr, flush=True)
    part.rename(out)


if __name__ == "__main__":
    main(*sys.argv[1:])
