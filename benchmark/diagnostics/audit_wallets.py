"""What the labels of the Elliptic++ wallet graph, and of Elliptic, measure. Writes results/audit_wallets.json in about
3 minutes.

    python -m benchmark.diagnostics.audit_wallets <folder with the csv files>      (see benchmark/datasets/elliptic.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from benchmark.datasets.elliptic import load
from benchmark.diagnostics.entities import concentration, joined, lookup
from benchmark.diagnostics.holdout import neighbor_means, scored, splits, summary, trees
from benchmark.diagnostics.labels import direction, neighbor_labels
from benchmark.diagnostics.rules import single_columns

SHARE = 0.7  # the share of the source paper
SEEDS = 10


def main(folder: str, out: str = "results/audit_wallets.json") -> None:
    g = load(folder)
    source, payer, entity, tx_y, tx_entity, x = g.source, g.payer, g.entity, g.tx_y, g.tx_entity, g.x
    n, (a, ta), (b, tb) = len(source), g.pays, g.gets

    touch = lambda who, which, v: np.bincount(who[tx_y[which] == v], minlength=n)
    pays, gets = ({v: touch(*s, v) for v in (1, 0, -1)} for s in ((a, ta), (b, tb)))
    licit, unknown = pays[0] + gets[0], pays[-1] + gets[-1]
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
    res["payer_label"]["entities"] = concentration(entity, payer)

    # every payment as a pair of addresses, with the classes of the transactions behind it
    p = g.payments()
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
    e = g.tx_links
    known = (tx_entity[e] >= 0).all(axis=0)
    same = known & (tx_entity[e[0]] == tx_entity[e[1]])
    res["elliptic_transactions"] = {
        "positive_positive_with_one_payer": float(same[(tx_y[e] == 1).all(axis=0)].mean()),
        "all": neighbor_labels(e, tx_y),
        "between_entities": neighbor_labels(e[:, known & ~same], tx_y),
        "entities": concentration(tx_entity[tx_entity >= 0], tx_y[tx_entity >= 0]),
    }

    with_nb = np.hstack([x, neighbor_means(x, pairs)])
    rows, res["best_single_columns"] = [], {}
    for label, y, (who, which) in (("source", source, (side, via)), ("payer", payer, (a, ta))):
        res["best_single_columns"][label] = single_columns(x[y >= 0], y[y >= 0], g.names).head(5).to_dict("records")
        in_time = g.time_order(label)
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
