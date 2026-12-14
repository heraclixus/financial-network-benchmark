"""Why do the two ways of counting disagree on the as-of wallet graph? (DESIGN.md 6.3)

    uv run python pilot/wallet_owner_check.py <Elliptic++ folder>      about two minutes

Written after the result was seen, so it explains that result and does not test anything.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.diagnostics.edge_control import elliptic_wallets_as_of, inputs, trees

SEEDS = 5
INPUTS = ("own", "real", "rewired in strata")

tasks = elliptic_wallets_as_of(sys.argv[1])
for name in ("as of the labeling payment", "whole life, with the as-of recipe"):
    t = tasks[name]
    rows = np.flatnonzero(t.y >= 0)
    y, owner = t.y[rows], t.owner[rows]
    train, test = (m[rows] for m in t.in_time[0])
    d = pd.DataFrame({"y": y[test], "owner": owner[test]} | {i: 0.0 for i in INPUTS})
    for seed in range(SEEDS):
        given = inputs(t, rows, np.random.default_rng([seed, 1]), {})
        for i in INPUTS:
            d[i] += trees(given[i], y, train, test, seed) / SEEDS
    size = d[d.y == 1].groupby("owner").size().sort_values(ascending=False)
    print(f"\n{name}: {size.sum()} illicit test addresses, {len(size)} owners, {(size == 1).sum()} with one address, ten largest hold {size[:10].sum() / size.sum():.0%}")
    for drop in (0, 1, 3, 10):
        e = d[~d.owner.isin(size.index[:drop])]
        by_address = {i: average_precision_score(e.y, e[i]) for i in INPUTS}
        print(f"  without the {drop} largest illicit owners, by address:", ", ".join(f"{i} {v:.3f}" for i, v in by_address.items()), f"| gain {by_address['real'] - by_address['rewired in strata']:+.3f}")
