"""Trivial rules and link checks on T-Finance, DGraph-Fin, FDCompCN and FiGraph. Writes results/audit_core.json.

    python -m benchmark.diagnostics.audit_core <tfinance.npz> <fdcompcn.npz> <dgraphfin.npz>

The first two come from benchmark/datasets/convert_dgl.py, the third from https://dgraph.xinye.com (registration),
FiGraph from benchmark.datasets.figraph.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

from benchmark.datasets.figraph import YEARS, load
from benchmark.diagnostics.entities import concentration, lookup, verify
from benchmark.diagnostics.holdout import neighbor_means, scored, splits, summary, trees
from benchmark.diagnostics.labels import direction, neighbor_labels, undirected
from benchmark.diagnostics.rules import best_threshold, single_columns

SHA256 = {
    "tfinance": "c43ea961398c1962f06902dfdc77fda3473cd5b0f89f97b747016248584c1c71",
    "fdcompcn": "a9ae6e68c5455fb81ce41c4919bb1888924f1da5047bd2d12cbae19ae55a32c6",
    "dgraphfin": "95470dab2c48523f7118a92204c090de37a957bb053bd5841c7bdba09558ba85",
}
SEEDS = 10


def degrees(pairs: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(pairs.ravel(), minlength=n)


def columns(x: np.ndarray, y: np.ndarray, names: list[str], extra: dict[str, np.ndarray]) -> dict:
    """The best columns of the dataset, and what its graph and its file order give away on their own."""
    lab = y >= 0
    extra = extra | {"position in the file": np.arange(len(y))}
    show = lambda t, k: t.head(k).to_dict("records")
    return {"features": show(single_columns(x[lab], y[lab], names), 5),
            "not_features": show(single_columns(np.column_stack(list(extra.values()))[lab], y[lab], list(extra)), len(extra))}


def compare(y: np.ndarray, inputs: dict[str, np.ndarray], share: float, seeds: int, entity: np.ndarray | None = None, only: np.ndarray | None = None) -> list[dict]:
    """Trees on each input under a random split, and with entities held out if there are any."""
    y = y if only is None else np.where(only, y, -1)
    rows = []
    for seed in range(seeds):
        for split, (train, test) in splits(y, np.arange(len(y)) if entity is None else entity, share, seed).items():
            if split == "random" or entity is not None:
                rows += [{"split": split, "method": f"trees, {k}", **scored(y[test], trees(v, y, train, test))} for k, v in inputs.items()]
                if entity is not None:
                    rows.append({"split": split, "method": "copy the label of the entity", **scored(y[test], lookup(np.arange(len(y)), entity, y, train)[0][test])})
    return summary(rows)


def t_finance(path: str) -> dict:
    z = np.load(verify(Path(path), SHA256["tfinance"]))
    x, y = z["feature"], z["label"].argmax(axis=1)
    pairs = undirected(z["edges__E"])
    deg, activity = degrees(pairs, len(y)), x[:, 1]
    cut = -best_threshold(-activity, y)[1]
    low = activity <= cut
    by_class = lambda v: {"fraud": float(v[y == 1].mean()), "normal": float(v[y == 0].mean())}
    learned = []
    for seed in range(SEEDS):  # the threshold read from 40% of the labels, as in the source paper, and scored on the rest
        train, test = splits(y, np.arange(len(y)), 0.4, seed)["random"]
        hit = -activity[test] >= best_threshold(-activity[train], y[train])[1]
        learned.append({"split": "random", "method": "x1 below a threshold", "f1": f1_score(y[test], hit), "macro_f1": f1_score(y[test], hit, average="macro")})
    inputs = {"features": x, "features and neighbor means": np.hstack([x, neighbor_means(x, pairs)])}
    active = np.where(low, -1, y)
    return {
        "columns": columns(x, y, [f"x{i}" for i in range(x.shape[1])], {"number of links": deg}),
        "one_threshold_learned_from_40_percent": summary(learned),
        "inactive": {
            "rule": f"x1 <= {cut:g}", "accounts": int(low.sum()), "fraud_share": float(y[low].mean()), "share_of_all_fraud": float(low[y == 1].mean()),
            "median_links": {"fraud": float(np.median(deg[low & (y == 1)])), "normal": float(np.median(deg[low & (y == 0)]))},
            "accounts_with_100_links_or_more": {k: [int((low & (deg >= 100) & (y == v)).sum()), int(((deg >= 100) & (y == v)).sum())] for k, v in (("fraud", 1), ("normal", 0))},
        },
        "x1_below_number_of_links": by_class(activity < deg),
        "neighbor_labels": neighbor_labels(pairs, y),
        "neighbor_labels_active_accounts": neighbor_labels(pairs, active),
        "splits": compare(y, inputs, 0.4, SEEDS),
        "splits_active_accounts_only": compare(y, inputs, 0.4, SEEDS, only=~low),
    }


def fdcompcn(path: str) -> dict:
    z = np.load(verify(Path(path), SHA256["fdcompcn"]))
    x, y = z["feature"], z["label"]
    n = len(y)
    pairs = undirected(z["edges_homo"])
    deg = degrees(pairs, n)
    return {
        "columns": columns(x, y, [f"x{i}" for i in range(x.shape[1])], {"number of links": deg}),
        "companies_without_a_link": float((deg == 0).mean()),
        "fraud_share_by_twentieth_of_the_file": [float(v.mean()) for v in np.array_split(y, 20)],
        "neighbor_labels": {k.removeprefix("edges_"): neighbor_labels(z[k], y) for k in z.files if k.startswith("edges_")},
        "splits": compare(y, {
            "features": x,
            "features and neighbor means": np.hstack([x, neighbor_means(x, pairs), deg[:, None]]),
            "features and position in the file": np.column_stack([x, np.arange(n)]),
        }, 0.4, SEEDS),
    }


def dgraph(path: str) -> dict:
    z = np.load(verify(Path(path), SHA256["dgraphfin"]))
    x, e, t = z["x"].astype(np.float32), z["edge_index"].T.astype(np.int64), z["edge_timestamp"].astype(np.int64)
    y = np.where(z["y"] < 2, z["y"], -1)  # classes 2 and 3 never borrowed
    n, lab, src = len(y), y >= 0, e[0]
    out, into = np.bincount(src, minlength=n), np.bincount(e[1], minlength=n)
    first = np.full(n, np.iinfo(np.int64).max)
    np.minimum.at(first, src, t)
    at_first = np.bincount(src, weights=t == first[src], minlength=n)
    later = out - at_first
    some = lab & (out > 0)
    low = lambda v, m: float(roc_auc_score(y[m], -v[m]))
    share = lambda v, m: {"fraud": float(v[m & (y == 1)].mean()), "normal": float(v[m & (y == 0)].mean())}
    periods = np.quantile(first[some], [0, 0.25, 0.5, 0.75, 1])
    pairs = undirected(e)
    neighbors = neighbor_means(x, pairs)
    return {
        "columns": columns(np.where(x == -1, np.nan, x), y, [f"x{i}" for i in range(x.shape[1])], {
            "contacts named": out, "named as contact by": into, "missing features": (x == -1).sum(axis=1)}),
        "contacts_named": {
            "none": share(out == 0, lab), "some_added_after_the_first_date": share(later > 0, some),
            "auroc_of_few_contacts": {"all, every borrower": low(out, lab), "all, borrowers with one or more": low(out, some),
                                      "on the first date, borrowers with one or more": low(at_first, some), "added later, borrowers with one or more": low(later, some)},
        },
        "fraud_share_by_quarter_of_first_date": [{"first_date": [int(a), int(b)], "fraud_share": float(y[m].mean())} for a, b in zip(periods[:-1], periods[1:])
                                                 for m in [some & (first >= a) & ((first < b) | (b == periods[-1]))]],
        "neighbor_labels": neighbor_labels(pairs, y),
        "direction": direction(e, y),
        "splits": compare(y, {
            "features": x,
            "features and contacts of the first date": np.column_stack([x, at_first]),
            "features and all contacts": np.column_stack([x, out]),
            "features and neighbor means": np.hstack([x, neighbors]),
            "features, neighbor means and degrees": np.column_stack([x, neighbors, out, into]),
        }, 0.7, 5),
    }


def figraph() -> dict:
    g = load()
    y, n = g.y.astype(np.int64), len(g.y)
    company = np.unique(g.group, return_inverse=True)[1]
    years, links = [], []
    for year in YEARS:
        now = np.full(len(g.entity_names), -1)
        now[g.group[g.node_time == year]] = y[g.node_time == year]
        links.append({"year": year, **neighbor_labels(g.edge_index[:, g.edge_time == year], now)})
        if year < 2019:
            continue
        train, test = g.node_time < year, g.node_time == year
        before = dict(zip(g.group[g.node_time == year - 1], y[g.node_time == year - 1]))
        years.append({"year": year,
                      "labeled last year": scored(y[test], np.array([before.get(c, 0) for c in g.group[test]], float)),
                      "share of earlier years labeled": scored(y[test], lookup(np.arange(n), company, y, train)[0][test]),
                      "trees, features": scored(y[test], trees(g.x, y, train, test))})
    return {
        "columns": columns(g.x, y, list(g.feature_names), {"year": g.node_time, "missing features": np.isnan(g.x).sum(axis=1)}),
        "companies": concentration(company, y),
        "neighbor_labels_by_year": links,
        "splits": compare(y, {"features": g.x}, 0.6, SEEDS, entity=company),
        "time_order": years,
    }


def main(tfinance: str, comp: str, dgraphfin: str, out: str = "results/audit_core.json") -> None:
    res = {"T-Finance": t_finance(tfinance), "FDCompCN": fdcompcn(comp), "FiGraph": figraph(), "DGraph-Fin": dgraph(dgraphfin)}
    text = json.dumps(res, indent=1, allow_nan=False)
    Path(out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:])
