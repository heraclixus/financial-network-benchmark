"""The seven core graphs in one form, with what the protocols need to know about each. (DESIGN.md 4.1, 5.2)"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from benchmark.diagnostics import edge_control


@dataclass
class Graph:
    name: str
    x: np.ndarray  # (n, d), NaN where the source has nothing
    links: np.ndarray  # (2, E)
    directed: bool
    y: np.ndarray  # 1, 0, or -1 for unlabeled
    owner: np.ndarray  # nodes of one entity; a node without one is its own owner
    known: np.ndarray | None = None  # when the label of a node became known; None: the graph has no usable time
    split: float | None = None  # what is known by then may train under T
    after: np.ndarray | None = None  # labeled nodes of the test period
    delay: int | None = None  # extra periods before a label is known, under T+d
    test_share: float = 0.4  # of the labeled nodes, or of those of the test period
    redraw_test: bool = False  # a new test set for every draw, where a few owners decide the result
    draws: int = 20
    sources: tuple[str, ...] = ("R",)
    background: np.ndarray | None = None  # unlabeled nodes an analyst would also have to rank
    subsets: dict[str, np.ndarray] = field(default_factory=dict)  # parts of the test nodes that are reported on their own


def own(n: int) -> np.ndarray:
    return np.arange(n)


def elliptic(folder: str) -> Graph:
    from benchmark.datasets.elliptic import LAST_TRAIN_STEP, load

    g = load(folder)
    late = g.tx_step > LAST_TRAIN_STEP
    owner = np.where(g.tx_entity >= 0, g.tx_entity, g.entity.max() + 1 + np.arange(len(g.tx_y)))
    return Graph("elliptic", g.tx_x, g.tx_links, True, g.tx_y, owner, known=g.tx_step, split=LAST_TRAIN_STEP, after=(g.tx_y >= 0) & late, delay=5, test_share=0.5,
                 sources=("R", "N", "T", "T+d"), background=(g.tx_y < 0) & late)


def elliptic_wallets(folder: str) -> Graph:
    """An address at the end of a time step. It is labeled in the step of the payment that gives its label, and nowhere else."""
    from benchmark.datasets.elliptic import LAST_TRAIN_STEP, load
    from benchmark.datasets.elliptic_as_of import states

    g = load(folder)
    keys, _ = states(g)
    a, step = keys.a.to_numpy(), keys.step.to_numpy()
    t = edge_control.elliptic_wallets_as_of(folder)["as of the labeling payment"]
    last = np.zeros(len(g.payer), np.int64)
    np.maximum.at(last, a, step)
    return Graph("elliptic_wallets", t.x, t.links, True, t.y, t.owner, known=step, split=LAST_TRAIN_STEP, after=t.in_time[0][1], delay=5, test_share=0.5,
                 sources=("R", "N", "T", "T+d"), background=(g.payer[a] < 0) & (step == last[a]) & (step > LAST_TRAIN_STEP))


def bitcoin_m(path: str) -> Graph:
    t = edge_control.bitcoin_m(path)["published label"]
    return Graph("bitcoin_m", t.x, t.links, True, t.y, t.owner, redraw_test=True, draws=10, background=t.y < 0)


def t_finance(path: str) -> Graph:
    t = edge_control.t_finance(path)["all accounts"]
    return Graph("t_finance", t.x, t.links, False, t.y, own(len(t.y)), subsets={"x1 above 38": t.x[:, 1] > 38})


def dgraph_fin(path: str) -> Graph:
    t = edge_control.dgraph_fin(path)["borrowers"]
    return Graph("dgraph_fin", t.x, t.links, True, t.y, own(len(t.y)), draws=5, sources=("R", "N"), background=t.y < 0)


def figraph() -> Graph:
    """A company in a year. Trained on 2014 to 2018, tested on 2019 to 2022."""
    from benchmark.datasets.figraph import load

    g, t = load(), edge_control.figraph()["published label"]
    year, split = g.node_time.astype(np.int64), 2018
    before = np.zeros(t.owner.max() + 1, bool)
    before[t.owner[(t.y == 1) & (year <= split)]] = True
    return Graph("figraph", t.x, t.links, False, t.y, t.owner, known=year, split=split, after=year > split, delay=2, test_share=0.5, sources=("R", "T", "T+d"),
                 subsets={"companies never penalized before": ~before[t.owner]})


def usdt_freezes(path: str) -> Graph:
    """Time order only, with the real date of every freeze. Half of its 109 test groups would be too few."""
    from benchmark.datasets.usdt_freezes import load, time_order

    g, t = load(path), edge_control.usdt_freezes(path)["frozen by Tether"]
    k = len(g.label_time)
    train, test, _ = time_order(g)
    fill = lambda m: np.r_[m, np.zeros(len(t.y) - k, bool)]
    return Graph("usdt_freezes", t.x, t.links, True, t.y, t.owner, known=np.where(fill(train), 0, 1), split=0, after=fill(test), test_share=1.0, sources=("T",))


CORE = {f.__name__: f for f in (elliptic, elliptic_wallets, bitcoin_m, t_finance, dgraph_fin, figraph, usdt_freezes)}
