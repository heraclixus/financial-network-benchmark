"""What the labels of Bitcoin-M (DIAM) measure. Writes results/audit_bitcoin_m.json in about 5 minutes.

    python -m benchmark.diagnostics.audit_bitcoin_m BitcoinM_graph_dict.npz      (see benchmark/datasets/bitcoin_m.py)
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from benchmark.datasets.bitcoin_m import load
from benchmark.diagnostics.entities import concentration, lookup
from benchmark.diagnostics.holdout import neighbor_means, scored, splits, summary, trees
from benchmark.diagnostics.labels import neighbor_labels, undirected
from benchmark.diagnostics.rules import single_columns

SHARE = 0.5  # the source paper trains on half of the labeled nodes
SEEDS = 10
HIDDEN_SEEDS = 7


def main(path: str, out: str = "results/audit_bitcoin_m.json") -> None:
    g = load(path)
    x, y, edges, wallet = g.x, g.y, g.edges, g.wallet
    n, lab = len(y), y >= 0
    pairs = undirected(edges)
    inside = wallet[pairs[0]] == wallet[pairs[1]]
    ends = y[pairs]
    res = {
        "first_and_last_time": [datetime.fromtimestamp(t, timezone.utc).isoformat() for t in (g.time.min(), g.time.max())],
        "transactions_rebuilt": int(g.tx.max() + 1),
        "wallets": concentration(wallet, y),
        "pairs_inside_one_wallet": {name: float(inside[s].mean()) for name, s in {
            "positive_positive": (ends == 1).all(axis=0), "normal_normal": (ends == 0).all(axis=0),
            "mixed": (ends >= 0).all(axis=0) & (ends[0] != ends[1])}.items()},
        "neighbor_labels": neighbor_labels(pairs, y),
        "neighbor_labels_between_wallets": neighbor_labels(pairs[:, ~inside], y),
        "best_single_columns": single_columns(x[lab], y[lab], [f"x{i}" for i in range(x.shape[1])]).head(5).to_dict("records"),
    }
    with_nb = np.hstack([x, neighbor_means(x, pairs)])
    rows = []
    for seed in range(SEEDS):
        for split, (train, test) in splits(y, wallet, SHARE, seed).items():
            key = {"split": split}
            rows.append({**key, "method": "copy the label of the wallet", **scored(y[test], lookup(np.arange(n), wallet, y, train)[0][test])})
            rows.append({**key, "method": "trees, features", **scored(y[test], trees(x, y, train, test))})
            rows.append({**key, "method": "trees, features and neighbor means", **scored(y[test], trees(with_nb, y, train, test))})
    res["splits"] = summary(rows)
    # each of the ten largest positive wallets hidden in turn, against a random half of the normal wallets, hidden too
    ids, size = np.unique(wallet[y == 1], return_counts=True)
    res["one_wallet_hidden"] = []
    for w in ids[np.argsort(-size, kind="stable")[:10]]:
        auroc = []
        for seed in range(HIDDEN_SEEDS):
            normal_test = (y == 0) & (np.random.default_rng(seed).random(wallet.max() + 1) < 0.5)[wallet]
            test = normal_test | (wallet == w) & lab
            auroc.append(float(roc_auc_score(y[test], trees(with_nb, y, lab & ~test, test))))
        res["one_wallet_hidden"].append({"addresses": int((y[wallet == w] == 1).sum()), "auroc": [float(np.median(auroc)), min(auroc), max(auroc)]})
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
