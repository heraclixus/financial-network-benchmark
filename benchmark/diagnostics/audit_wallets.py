"""What the labels of the Elliptic++ wallet graph, and of Elliptic, measure. Writes results/audit_wallets.json in about
3 minutes.

    uvx gdown --folder https://drive.google.com/drive/folders/1MRPXz79Lu_JGLlJ21MDfML44dKN9R08l
    python -m benchmark.diagnostics.audit_wallets <folder with the csv files>

Elliptic labels a transaction by the party that controls its input addresses. Two wallet labels follow:
- source: the one in wallets_classes.csv; illicit if the address is on either side of an illicit transaction;
- payer: illicit (licit) if the address pays in an illicit (licit) transaction, unknown if it never pays in either.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.diagnostics.entities import concentration, joined, lookup, verify
from benchmark.diagnostics.holdout import neighbor_means, scored, splits, summary, trees
from benchmark.diagnostics.labels import direction, neighbor_labels
from benchmark.diagnostics.rules import single_columns

SHA256 = {
    "wallets_classes.csv": "4e5132c99f941666bf1fefd4100a1428d339c9252ec6987909e1adf8eac902f9",
    "wallets_features.csv": "317daca2810c355ddfdb8c0dab34cf11d1aa90567fe975090c7e5a901386eb77",
    "AddrTx_edgelist.csv": "f5f903f752387f66a1bccaeff54e293b2e8470fcddf5eb56b88aa06fd23a8f3b",
    "TxAddr_edgelist.csv": "9f5afbdde7bc3d91fb7a4655be55799d6504cd0063ae55a0753a5a41189932b8",
    "txs_classes.csv": "013a11742969071a906878ded0319571df0657f9b7133e5c6cdb36217bf0d240",
    "txs_features.csv": "2db326ec8ddb68f1d810c1834e1ff62e0a8300378f0984a1e3b2ca82a439821b",
    "txs_edgelist.csv": "a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e",
}
SHARE = 0.7  # the share of the source paper
SEEDS = 10
LAST_TRAIN_STEP = 34
NEVER = 99


def main(folder: str, out: str = "results/audit_wallets.json") -> None:
    files = {p.name: p for p in Path(folder).rglob("*.csv")}
    read = lambda name, **kw: pd.read_csv(verify(files[name], SHA256[name]), **kw)
    to_label = {1: 1, 2: 0, 3: -1}
    wallets = read("wallets_classes.csv")
    n, source = len(wallets), wallets["class"].map(to_label).to_numpy()
    node = pd.Series(np.arange(n), index=wallets["address"])
    txs = read("txs_classes.csv")
    m, tx_y = len(txs), txs["class"].map(to_label).to_numpy()
    tx = pd.Series(np.arange(m), index=txs["txId"])
    step = read("txs_features.csv", usecols=["txId", "Time step"]).set_index("txId")["Time step"].reindex(txs["txId"]).to_numpy()
    paid, got = read("AddrTx_edgelist.csv"), read("TxAddr_edgelist.csv")
    a, ta = node[paid["input_address"]].to_numpy(), tx[paid["txId"]].to_numpy()
    b, tb = node[got["output_address"]].to_numpy(), tx[got["txId"]].to_numpy()

    touch = lambda who, which, v: np.bincount(who[tx_y[which] == v], minlength=n)
    pays, gets = ({v: touch(*s, v) for v in (1, 0, -1)} for s in ((a, ta), (b, tb)))
    licit, unknown = pays[0] + gets[0], pays[-1] + gets[-1]
    payer = np.where(pays[1] > 0, 1, np.where(pays[0] > 0, 0, -1))
    printed_rule = np.where(pays[1] + gets[1] > 0, 1, np.where((licit > 0) & ((unknown == 0) | (unknown > 3.7 * licit)), 0, -1))
    only_got = (source == 1) & (pays[1] == 0)
    res = {
        "source_label": {
            "disagree_with_the_printed_rule": int((printed_rule != source).sum()),
            "illicit_iff_in_an_illicit_transaction": bool(((source == 1) == (pays[1] + gets[1] > 0)).all()),
            "unknown_although_in_a_licit_transaction": int(((source == -1) & (licit > 0)).sum()),
            "of_them_for_too_few_unknown_ones": int(((source == -1) & (licit > 0) & (unknown <= 3.7 * licit)).sum()),
            "illicit": int((source == 1).sum()),
            "illicit_only_for_receiving": int(only_got.sum()),
            "of_them_paying_in_a_licit_transaction": int((only_got & (pays[0] > 0)).sum()),
            "licit": int((source == 0).sum()),
            "licit_only_for_receiving": int(((source == 0) & (pays[0] == 0)).sum()),
            "largest_licit_group_joined_by_labeled_transactions": None,
        },
        "payer_label": {"labeled": int((payer >= 0).sum()), "unknown_in_source": int(((payer >= 0) & (source == -1)).sum()),
                        "pays_in_both_illicit_and_licit": int(((pays[1] > 0) & (pays[0] > 0)).sum())},
    }
    side, via = np.r_[a, b], np.r_[ta, tb]
    in_licit = (tx_y[via] == 0) & (source[side] == 0)
    group = joined(side[in_licit], via[in_licit], n)
    res["source_label"]["largest_licit_group_joined_by_labeled_transactions"] = int(np.bincount(group[source == 0]).max())
    entity = joined(a, ta, n)
    res["payer_label"]["entities"] = concentration(entity, payer)

    # every payment as a pair of addresses, with the classes of the transactions behind it
    p = pd.DataFrame({"a": a, "t": ta}).merge(pd.DataFrame({"b": b, "t": tb}), on="t")
    p = p[p.a != p.b]
    key, at = np.unique(np.minimum(p.a, p.b).to_numpy() * n + np.maximum(p.a, p.b).to_numpy(), return_inverse=True)
    pairs = np.stack([key // n, key % n])
    behind = {v: np.bincount(at[tx_y[p.t] == v], minlength=len(key)) > 0 for v in (1, 0)}
    both1 = (source[pairs] == 1).all(axis=0)
    between = entity[pairs[0]] != entity[pairs[1]]
    res["pairs"] = {
        "positive_positive_with_an_illicit_transaction_behind": float(behind[1][both1].mean()),
        "source": neighbor_labels(pairs, source),
        "source_only_unlabeled_transactions_behind": neighbor_labels(pairs[:, ~behind[1] & ~behind[0]], source),
        "payer": neighbor_labels(pairs, payer),
        "payer_between_entities": neighbor_labels(pairs[:, between], payer),
        "direction": {"source": direction(p[["a", "b"]].to_numpy().T, source), "payer": direction(p[["a", "b"]].to_numpy().T, payer)},
    }

    # Elliptic's own graph: transactions, each with the entity that pays
    tx_entity = np.full(m, -1)
    tx_entity[ta] = entity[a]
    e = read("txs_edgelist.csv")
    e = np.stack([tx[e.iloc[:, 0]].to_numpy(), tx[e.iloc[:, 1]].to_numpy()])
    known = (tx_entity[e] >= 0).all(axis=0)
    same = known & (tx_entity[e[0]] == tx_entity[e[1]])
    res["elliptic_transactions"] = {
        "positive_positive_with_one_payer": float(same[(tx_y[e] == 1).all(axis=0)].mean()),
        "all": neighbor_labels(e, tx_y),
        "between_entities": neighbor_labels(e[:, known & ~same], tx_y),
        "entities": concentration(tx_entity[tx_entity >= 0], tx_y[tx_entity >= 0]),
    }

    first = np.full(n, NEVER)
    np.minimum.at(first, side, step[via])
    f = read("wallets_features.csv").drop_duplicates("address").set_index("address").drop(columns="Time step").loc[wallets["address"]]
    x = f.to_numpy(np.float32)
    with_nb = np.hstack([x, neighbor_means(x, pairs)])
    rows, res["best_single_columns"] = [], {}
    for label, y, (who, which) in (("source", source, (side, via)), ("payer", payer, (a, ta))):
        res["best_single_columns"][label] = single_columns(x[y >= 0], y[y >= 0], f.columns).head(5).to_dict("records")
        dated = np.full(n, NEVER)  # step of the first transaction that gives the address its label
        s = (y[who] >= 0) & (tx_y[which] == y[who])
        np.minimum.at(dated, who[s], step[which[s]])
        in_time = ((y >= 0) & (dated <= LAST_TRAIN_STEP), (y >= 0) & (first > LAST_TRAIN_STEP))
        for seed in range(SEEDS):
            todo = splits(y, entity, SHARE, seed) | ({"time order": in_time} if seed == 0 else {})
            for split, (train, test) in todo.items():
                key = {"label": label, "split": split}
                score, reached = lookup(who, which, y, train)
                rows.append({**key, "method": "copy the label of a shared transaction", **scored(y[test], score[test]), "reached": float(reached[test].mean())})
                rows.append({**key, "method": "trees, features", **scored(y[test], trees(x, y, train, test))})
                rows.append({**key, "method": "trees, features and neighbor means", **scored(y[test], trees(with_nb, y, train, test))})
    res["splits"] = summary(rows)
    text = json.dumps(res, indent=1)
    Path(out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
