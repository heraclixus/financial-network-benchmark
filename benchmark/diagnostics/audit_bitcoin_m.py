"""What the labels of Bitcoin-M (DIAM) measure. Writes results/audit_bitcoin_m.json in about 5 minutes.

    curl -LO https://huggingface.co/datasets/Tommy-DING/crypto-illicit-account-detection-multigraphs/resolve/2b78597327f14cc21cb43d4934a6023045a5cfa4/BitcoinM_graph_dict.npz
    python -m benchmark.diagnostics.audit_bitcoin_m BitcoinM_graph_dict.npz

The columns of edge_attr are, in the file, number of inputs, number of outputs, input amount, output amount, time.
The readme lists the amounts first.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from benchmark.diagnostics.entities import concentration, joined, lookup, rebuild_transactions, verify
from benchmark.diagnostics.holdout import neighbor_means, scored, splits, summary, trees
from benchmark.diagnostics.labels import neighbor_labels, undirected
from benchmark.diagnostics.rules import single_columns

SHA256 = "c8400675d350e149e3504896f5b19b54e050569042ada45ba4b925a0a595caf4"
SHARE = 0.5  # the source paper trains on half of the labeled nodes
SEEDS = 10
HIDDEN_SEEDS = 7


def main(path: str, out: str = "results/audit_bitcoin_m.json") -> None:
    z = np.load(verify(Path(path), SHA256), allow_pickle=False)
    edges, attr, y, x = z["edge_index"], z["edge_attr"], z["y"].astype(np.int64), z["X"].astype(np.float32)
    n, lab = len(y), y >= 0
    tx = rebuild_transactions(edges, attr[:, [0, 1, 4]], attr[:, 2], attr[:, 3])
    wallet = joined(edges[0], tx, n)
    pairs = undirected(edges)
    inside = wallet[pairs[0]] == wallet[pairs[1]]
    ends = y[pairs]
    res = {
        "first_and_last_time": [datetime.fromtimestamp(t, timezone.utc).isoformat() for t in (attr[:, 4].min(), attr[:, 4].max())],
        "transactions_rebuilt": int(tx.max() + 1),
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
