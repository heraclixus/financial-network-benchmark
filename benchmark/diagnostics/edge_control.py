"""Does it help to know who is linked, or only how many links a node has? (DESIGN.md section 6, item 4)

    python -m benchmark.diagnostics.edge_control <graph> <file or folder>      writes results/edge_control/<graph>.json

    elliptic, elliptic_wallets, elliptic_wallets_as_of   folder of benchmark/datasets/elliptic.py
    bitcoin_m                    file of benchmark/datasets/bitcoin_m.py
    t_finance, fdcompcn          files of benchmark/datasets/convert_dgl.py
    dgraph_fin                   dgraphfin.npz
    figraph                      no argument; benchmark/datasets/figraph.py
    usdt_freezes                 file of benchmark/datasets/usdt_freezes.py

Every model is the same boosted trees. They differ in what they get:
- features: the node's own features;
- own: the same and the node's numbers of links;
- real: the same and the mean features of the neighbors;
- rewired: the same after the links are drawn anew; every node keeps its numbers of links;
- rewired in strata: links are exchanged only with links of the same time step, year or type, so that "my neighbors are
  of my time" is kept;
- between owners: real links, without those that join two nodes of one owner; and the same links rewired in strata.

The gain from who is linked is real minus rewired in strata (or rewired, without strata). Splits are those settled in 6.1 and 6.2.
Every draw has its own split, model seed and rewiring, shared by all inputs. The time-ordered split is one split, so there
the owners of the test nodes are resampled as well.

Where nodes have owners, auprc_by_owner gives every owner the same weight, spread over its test nodes: a few owners with
hundreds of nodes can otherwise make the result.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from benchmark.diagnostics.holdout import neighbor_means, splits, trees

SHARE = 0.7
RESAMPLES = 500


@dataclass
class Task:
    """One label on one graph. Nodes without an owner of their own have themselves as owner."""

    x: np.ndarray
    y: np.ndarray
    links: np.ndarray  # (2, E)
    directed: bool
    stratum: np.ndarray | None = None  # of each link
    owner: np.ndarray | None = None
    in_time: list[tuple[np.ndarray, np.ndarray]] | None = None  # train and test masks; several if the test moves by year
    draws: int = 10
    size_classes: bool = True  # for planted.py: draw as many fraudulent owners in every size class as there really are


def rewire_links(links: np.ndarray, directed: bool, stratum: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    """Draw the second ends of the links anew, within strata.

    Every node keeps its number of links, and with directed links the number each way. Links to oneself are exchanged
    away where the stratum allows it and dropped where it does not. A pair can come out linked twice.
    """
    a, b = links.copy()
    if not directed:
        turn = rng.random(len(a)) < 0.5
        a[turn], b[turn] = b[turn], a[turn]
    stratum = np.zeros(len(a), np.int8) if stratum is None else stratum
    place = np.argsort(stratum, kind="stable")
    b[place] = b[np.lexsort((rng.random(len(b)), stratum))]
    start = np.flatnonzero(np.r_[True, np.diff(stratum[place]) != 0])
    size = np.diff(np.r_[start, len(a)])
    block = np.empty(len(a), np.int64)
    block[place] = np.repeat(np.arange(len(start)), size)
    for i in np.flatnonzero(a == b):
        for j in place[start[block[i]] + rng.integers(0, size[block[i]], 50)]:
            if a[i] != b[j] and a[j] != b[i]:
                b[i], b[j] = b[j], b[i]
                break
    return np.stack([a, b])[:, a != b]


def inputs(t: Task, rows: np.ndarray, rng: np.random.Generator, fixed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """What each model gets, for the labeled nodes. `fixed` keeps what does not change between draws."""
    keep = between(t)
    if not fixed:
        n = len(t.y)
        ways = [np.bincount(t.links[0], minlength=n), np.bincount(t.links[1], minlength=n)]
        fixed["features"] = t.x[rows]
        fixed["own"] = np.column_stack([fixed["features"], *(w[rows] for w in (ways if t.directed else [ways[0] + ways[1]]))]).astype(np.float32)
        fixed["real"] = np.hstack([fixed["own"], neighbor_means(t.x, t.links, rows)])
        if keep is not None:
            fixed["real, between owners"] = np.hstack([fixed["own"], neighbor_means(t.x, t.links[:, keep], rows)])
    around = lambda links: np.hstack([fixed["own"], neighbor_means(t.x, links, rows)])
    out = fixed | {"rewired": around(rewire_links(t.links, t.directed, None, rng))}
    if t.stratum is not None:
        out["rewired in strata"] = around(rewire_links(t.links, t.directed, t.stratum, rng))
    if keep is not None:
        out["rewired, between owners"] = around(rewire_links(t.links[:, keep], t.directed, None if t.stratum is None else t.stratum[keep], rng))
    return out


def between(t: Task) -> np.ndarray | None:
    """Links that join two owners, or None where no link stays inside one."""
    if t.owner is None:
        return None
    keep = t.owner[t.links[0]] != t.owner[t.links[1]]
    return None if keep.all() else keep


def contrasts(t: Task) -> dict[str, tuple[str, str]]:
    null = "rewired" if t.stratum is None else "rewired in strata"
    out = {"number of links": ("own", "features"), "neighbors' features": ("real", "own"), "who is linked": ("real", null)}
    if between(t) is not None:
        out["who is linked, between owners"] = ("real, between owners", "rewired, between owners")
    return out


def measure(y: np.ndarray, score: np.ndarray, owner: np.ndarray | None) -> dict[str, float]:
    out = {"auprc": average_precision_score(y, score), "auroc": roc_auc_score(y, score)}
    if owner is not None:
        out["auprc_by_owner"] = average_precision_score(y, score, sample_weight=1 / np.bincount(owner)[owner])
    return out


def run(t: Task) -> dict:
    rows = np.flatnonzero(t.y >= 0)
    y, owner = t.y[rows], np.arange(len(rows)) if t.owner is None else np.unique(t.owner[rows], return_inverse=True)[1]
    metrics = ["auprc", "auroc"] + ([] if t.owner is None else ["auprc_by_owner"])
    of = lambda test: None if t.owner is None else owner[test]
    parts = None if t.in_time is None else [(a[rows], b[rows]) for a, b in t.in_time]
    values: dict[str, dict[str, list]] = {}
    sums: dict[str, list[np.ndarray]] = {}
    fixed: dict[str, np.ndarray] = {}
    for seed in range(t.draws):
        given = inputs(t, rows, np.random.default_rng([seed, 1]), fixed)
        todo = {"random" if t.owner is None else "owners held out": [splits(y, owner, SHARE, seed)["random" if t.owner is None else "entities held out"]]}
        if parts:
            todo["time order"] = parts
        for split, pieces in todo.items():
            for name, x in given.items():
                scores = [trees(x, y, train, test, seed) for train, test in pieces]
                each = [measure(y[test], s, of(test)) for s, (_, test) in zip(scores, pieces)]
                values.setdefault(split, {}).setdefault(name, []).append([float(np.mean([e[m] for e in each])) for m in metrics])
                if split == "time order":
                    before = sums.get(name)
                    sums[name] = scores if before is None else [p + q for p, q in zip(before, scores)]
        print(f"draw {seed + 1} of {t.draws}", file=sys.stderr, flush=True)
    res = {"labeled": len(y), "positive": int(y.sum()), "links": t.links.shape[1], "splits": {}}
    for split, by_name in values.items():
        v = {k: np.array(a) for k, a in by_name.items()}
        spread = lambda a: [float(np.median(a)), float(a.min()), float(a.max())]
        res["splits"][split] = {
            "inputs": {k: {m: spread(a[:, i]) for i, m in enumerate(metrics)} for k, a in v.items()},
            "gains": {k: {m: {"draws": spread(v[p][:, i] - v[q][:, i]), "draws_above_zero": int((v[p][:, i] > v[q][:, i]).sum()), "of": t.draws}
                          for i, m in enumerate(metrics)} for k, (p, q) in contrasts(t).items()},
        }
    if parts:
        for k, (p, q) in contrasts(t).items():
            for m, interval in resampled(y, owner, parts, sums[p], sums[q]).items():
                res["splits"]["time order"]["gains"][k][m]["resampled_owners_95"] = interval
    return res


def resampled(y: np.ndarray, owner: np.ndarray, parts: list, p: list[np.ndarray], q: list[np.ndarray]) -> dict[str, list[float]]:
    """95% interval of the difference between two summed scores when the owners of the test nodes are drawn again."""
    rng, diff, n = np.random.default_rng(0), [], owner.max() + 1
    for _ in range(RESAMPLES):
        times = rng.multinomial(n, np.full(n, 1 / n))
        each = []
        for (_, test), s, r in zip(parts, p, q):
            at = owner[test]
            take = np.repeat(np.arange(len(at)), times[at])
            if 0 < y[test][take].sum() < len(take):
                # an owner drawn twice weighs twice
                size = np.bincount(at)[at[take]]
                each.append([
                    average_precision_score(y[test][take], s[take]) - average_precision_score(y[test][take], r[take]),
                    roc_auc_score(y[test][take], s[take]) - roc_auc_score(y[test][take], r[take]),
                    average_precision_score(y[test][take], s[take], sample_weight=1 / size) - average_precision_score(y[test][take], r[take], sample_weight=1 / size),
                ])
        diff.append(np.mean(each, axis=0))
    low, high = np.quantile(diff, [0.025, 0.975], axis=0)
    return {m: [float(low[i]), float(high[i])] for i, m in enumerate(("auprc", "auroc", "auprc_by_owner"))}


def elliptic(folder: str) -> dict[str, Task]:
    from benchmark.datasets.elliptic import LAST_TRAIN_STEP, load

    g = load(folder)
    owner = np.where(g.tx_entity >= 0, g.tx_entity, g.entity.max() + 1 + np.arange(len(g.tx_y)))
    late = g.tx_step > LAST_TRAIN_STEP
    common = dict(y=g.tx_y, links=g.tx_links, directed=True, stratum=g.tx_step[g.tx_links[0]], owner=owner, in_time=[((g.tx_y >= 0) & ~late, (g.tx_y >= 0) & late)])
    return {
        "local features": Task(x=np.column_stack([g.tx_x[:, :93], g.tx_step]).astype(np.float32), **common),
        "all published features": Task(x=np.column_stack([g.tx_x, g.tx_step]).astype(np.float32), **common),
    }


def elliptic_wallets(folder: str) -> dict[str, Task]:
    from benchmark.datasets.elliptic import load

    g = load(folder)
    p = g.payments()
    p = p.assign(step=g.tx_step[p.t]).groupby(["a", "b"], sort=False).step.min().reset_index()
    return {"payer label": Task(x=g.x, y=g.payer, links=p[["a", "b"]].to_numpy().T, directed=True, stratum=p.step.to_numpy(), owner=g.entity, in_time=[g.time_order("payer")])}


def elliptic_wallets_as_of(folder: str) -> dict[str, Task]:
    """The same labels and the same test addresses, without the future (benchmark/datasets/elliptic_as_of.py).

    The first task is the one to quote. An address is scored at the end of the step of the payment that gives its label,
    on its features and its neighbors' at that moment and on the links of that step. The others change one thing each.
    """
    from benchmark.datasets.elliptic import LAST_TRAIN_STEP, load
    from benchmark.datasets.elliptic_as_of import states, until, whole_life

    g = load(folder)
    n, moment = len(g.payer), g.label_step("payer")
    train, test = g.time_order("payer")
    p = g.payments()
    p = p.assign(step=g.tx_step[p.t])

    keys, x = states(g)
    a, step = keys.a.to_numpy(), keys.step.to_numpy()
    scored = step == moment[a]
    by_step = p[["a", "b", "step"]].drop_duplicates()
    row = np.full((n, step.max() + 1), -1)
    row[a, step] = np.arange(len(a))
    at_moment = dict(
        y=np.where(scored, g.payer[a], -1), links=np.stack([row[by_step.a, by_step.step], row[by_step.b, by_step.step]]), directed=True,
        stratum=by_step.step.to_numpy(), owner=g.entity[a], in_time=[(scored & train[a], scored & test[a])],
    )

    first = lambda q: q.groupby(["a", "b"], sort=False).step.min().reset_index()
    early, late = first(p[p.step <= LAST_TRAIN_STEP]), first(p)
    ends = lambda q: q[["a", "b"]].to_numpy().T
    life, nobody = whole_life(g), np.zeros(n, bool)
    return {
        "as of the labeling payment": Task(x=x, **at_moment),
        "links as of the labeling payment, features over the whole life": Task(x=life[a], **at_moment),
        "training as of the split, test as of the end": Task(  # every address twice: at the split and at the end
            x=np.vstack([until(g, LAST_TRAIN_STEP), life]), y=np.r_[np.where(train, g.payer, -1), np.where(test, g.payer, -1)],
            links=np.hstack([ends(early), ends(late) + n]), directed=True, stratum=np.r_[early.step, late.step + 100], owner=np.r_[g.entity, g.entity],
            in_time=[(np.r_[train, nobody], np.r_[nobody, test])],
        ),
        "whole life, with the as-of recipe": Task(x=life, y=g.payer, links=ends(late), directed=True, stratum=late.step.to_numpy(), owner=g.entity, in_time=[(train, test)]),
    }


def bitcoin_m(path: str) -> dict[str, Task]:
    from benchmark.datasets.bitcoin_m import load

    g = load(path)
    links = np.unique(g.edges[:, g.edges[0] != g.edges[1]], axis=1)
    return {"published label": Task(x=g.x, y=g.y, links=links, directed=True, owner=g.wallet)}


def t_finance(path: str) -> dict[str, Task]:
    from benchmark.diagnostics.audit_core import SHA256
    from benchmark.diagnostics.entities import verify
    from benchmark.diagnostics.labels import undirected

    z = np.load(verify(Path(path), SHA256["tfinance"]))
    x, y, links = z["feature"].astype(np.float32), z["label"].argmax(axis=1), undirected(z["edges__E"])
    return {"all accounts": Task(x, y, links, directed=False), "accounts with x1 above 38": Task(x, np.where(x[:, 1] <= 38, -1, y), links, directed=False)}


def fdcompcn(path: str) -> dict[str, Task]:
    from benchmark.diagnostics.audit_core import SHA256
    from benchmark.diagnostics.entities import verify
    from benchmark.diagnostics.labels import undirected

    z = np.load(verify(Path(path), SHA256["fdcompcn"]))
    kinds = [undirected(z[k]) for k in z.files if k.startswith("edges_") and k != "edges_homo"]
    kind = np.repeat(np.arange(len(kinds)), [k.shape[1] for k in kinds])
    return {"published label": Task(z["feature"], z["label"], np.hstack(kinds), directed=False, stratum=kind)}


def dgraph_fin(path: str) -> dict[str, Task]:
    from benchmark.diagnostics.audit_core import SHA256
    from benchmark.diagnostics.entities import verify

    z = np.load(verify(Path(path), SHA256["dgraphfin"]))
    links = z["edge_index"].T.astype(np.int64)
    x = np.where(z["x"] == -1, np.nan, z["x"]).astype(np.float32)
    return {"borrowers": Task(x, np.where(z["y"] < 2, z["y"], -1), links, directed=True, stratum=z["edge_type"].astype(np.int64), draws=5)}


def figraph() -> dict[str, Task]:
    import pandas as pd

    from benchmark.datasets.figraph import MAYBE_NOT_AS_OF, YEARS, load
    from benchmark.temporal.spread import linked_companies

    g = load()
    x = pd.DataFrame(g.x[:, ~np.isin(g.feature_names, MAYBE_NOT_AS_OF)]).groupby(g.node_time).rank(pct=True).to_numpy(np.float32)
    links, year_of = [], []
    for year in YEARS:
        row = dict(zip(g.group[g.node_time == year].tolist(), np.flatnonzero(g.node_time == year).tolist()))
        pairs = {(min(c, o), max(c, o)) for c, others in linked_companies(g, year)["any"].items() for o in others}
        links += [(row[c], row[o]) for c, o in sorted(pairs)]
        year_of += [year] * len(pairs)
    in_time = [(g.node_time < year, g.node_time == year) for year in (2019, 2020, 2021, 2022)]
    return {"published label": Task(x, g.y.astype(np.int64), np.array(links).T, directed=False, stratum=np.array(year_of), owner=g.group.astype(np.int64), in_time=in_time)}


def freezes_task(g) -> Task:
    """Links are exchanged within a month and a kind: a frozen wallet's payer for the payer of another labeled wallet seen that month.

    Owners are the groups of frozen wallets. Every wallet around a labeled one is its own owner.
    """
    from benchmark.datasets.usdt_freezes import DAY, time_order

    k, n = len(g.label_time), len(g.y)
    a, b = g.edge_index.astype(np.int64)
    kind = (a < k) * 2 + (b < k)
    fill = lambda m: np.r_[m, np.zeros(n - k, bool)]
    train, test, _ = time_order(g)
    return Task(g.x, g.y.astype(np.int64), np.stack([a, b]), directed=True, stratum=g.node_time[a] // (30 * DAY) * 4 + kind,
                owner=np.r_[g.group.astype(np.int64), g.group.max() + 1 + np.arange(n - k)], in_time=[(fill(train), fill(test))],
                size_classes=False)  # only frozen wallets have groups, so the size of a group would give the label away


def usdt_freezes(path: str) -> dict[str, Task]:
    from benchmark.datasets.usdt_freezes import load

    return {"frozen by Tether": freezes_task(load(path))}


GRAPHS = {f.__name__: f for f in (elliptic, elliptic_wallets, elliptic_wallets_as_of, bitcoin_m, t_finance, fdcompcn, dgraph_fin, figraph, usdt_freezes)}


def main(graph: str, *source: str) -> None:
    res = {name: run(t) for name, t in GRAPHS[graph](*source).items()}
    out = Path("results/edge_control") / f"{graph}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
