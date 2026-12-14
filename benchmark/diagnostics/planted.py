"""Does the links test tell the truth? Fraud planted in a real graph. (DESIGN.md section 6.4)

    python -m benchmark.diagnostics.planted elliptic_wallets_as_of <folder> [plants]     writes results/planted/<graph>.json
    python -m benchmark.diagnostics.planted t_finance <file> [plants]
    python -m benchmark.diagnostics.planted <graph> <source> <plants> ten                 writes results/planted/<graph>_ten_draws.json
    python -m benchmark.diagnostics.planted <graph> <source> <plants> held_out            owners held out instead of time order; writes <graph>_owners_held_out.json

The graph, the features, the owners, the split and the set of labeled nodes are real. Only the labels are new, so it is
known whether who is linked matters. An owner is fraudulent with a chance that depends on three planted signals:
- own: a mix of its own features;
- number: its number of links to other owners;
- linked: a mix of the features of the other owners it is linked to, made independent of the number of links.
The number of fraudulent owners is, in expectation, the real one for every size class of owners and each side of the split.

On every plant the links test of edge_control.py is run with one draw. A gain is "claimed" when the 95% interval over
resampled test owners lies above zero. Where nothing is planted in the links a claim is a false alarm.

With "ten" the test is run as in edge_control.py: ten draws of model seed and rewiring (and of the split, where it is
random) on the same labels, and the interval is that of the summed scores. Fresh plants, two settings.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import norm, rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_predict

from benchmark.diagnostics.edge_control import GRAPHS, Task, between, inputs
from benchmark.diagnostics.holdout import neighbor_means, splits, trees

OWN, NUMBER = 1.0, 0.5
SIZES = (1, 2, 10, 100, 1000)  # size classes of owners, by labeled nodes: 1, 2 to 9, 10 to 99, 100 to 999, 1000 and more
LARGE = 100
COLUMNS = 5
RESAMPLES = 200
PLANTS = 40
WORKERS, THREADS = int(os.environ.get("WORKERS", 3)), int(os.environ.get("THREADS", 4))  # processes, and threads of each
DRAWS, FIRST_FRESH = 10, 100
GAINS = {"who is linked": ("real", "rewired"), "who is linked, between owners": ("real, between owners", "rewired, between owners")}


@dataclass(frozen=True)
class Setting:
    linked: float = 0.0  # weight of the signal in who is linked
    large_apart: bool = False  # owners with 100 or more labeled nodes are fraudulent regardless of any signal
    copied: float = 0.0  # chance that an owner linked to a fraudulent one is labeled fraud: a label made by the links
    missed: float = 0.0  # share of fraudulent owners labeled normal


SETTINGS = {
    "nothing in the links": Setting(),
    "weak": Setting(linked=0.5),
    "strong": Setting(linked=1.0),
    "strong, large owners apart": Setting(linked=1.0, large_apart=True),
    "nothing in the links, label copied along links": Setting(copied=0.3),
    "strong, 30% of fraud missed": Setting(linked=1.0, missed=0.3),
}


def scores(v: np.ndarray) -> np.ndarray:
    """Ranks turned into a standard normal."""
    return norm.ppf((rankdata(v) - 0.5) / len(v))


def scaled(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / max(v.std(), 1e-9)


def mean_of(v: np.ndarray, group: np.ndarray, n: int) -> np.ndarray:
    return np.bincount(group, v, n) / np.maximum(np.bincount(group, minlength=n), 1)


def mix(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The sum of a few randomly chosen columns, each as normal scores with a random sign."""
    good = []
    for c in rng.permutation(x.shape[1]):
        s = scores(np.nan_to_num(x[:, c], nan=-np.inf))
        if s.std() > 0.5:  # not nearly constant
            good.append(s * rng.choice([-1, 1]))
        if len(good) == COLUMNS:
            break
    return np.sum(good, axis=0)


@dataclass
class Signals:
    """One value per owner of at least one labeled node."""

    own: np.ndarray
    number: np.ndarray
    linked: np.ndarray
    linked_expected: np.ndarray  # what own and number say about linked


def owners_of(t: Task, rows: np.ndarray) -> np.ndarray:
    return np.arange(len(rows)) if t.owner is None else np.unique(t.owner[rows], return_inverse=True)[1]


def signals(t: Task, rows: np.ndarray, owner: np.ndarray, rng: np.random.Generator) -> Signals:
    n, keep = owner.max() + 1, between(t)
    links = t.links if keep is None else t.links[:, keep]
    count = np.bincount(links.ravel(), minlength=len(t.y))[rows].astype(float)
    own = scaled(mean_of(mix(t.x, rng)[rows], owner, n))
    total = np.bincount(owner, count, n)
    near = neighbor_means(mix(t.x, rng)[:, None].astype(np.float32), links, rows)[:, 0]
    near = np.bincount(owner, near * count, n) / np.maximum(total, 1)  # every link counts once
    linked, some = np.zeros(n), np.flatnonzero(total > 0)
    klass = np.searchsorted(np.unique(np.quantile(total[some], np.linspace(0, 1, 11)[1:-1])), total[some])
    for k in np.unique(klass):
        linked[some[klass == k]] = scores(near[some[klass == k]])
    number = scaled(scores(total))
    known = np.column_stack([own, number])
    return Signals(own, number, linked, cross_val_predict(HistGradientBoostingRegressor(random_state=0), known, linked, cv=5))


def intercepts(score: np.ndarray, stratum: np.ndarray, real: np.ndarray) -> np.ndarray:
    """One constant per stratum, so that the expected number of fraudulent owners is the real one."""
    out = np.zeros(len(score))
    for s in np.unique(stratum):
        at, goal = stratum == s, real[stratum == s].mean()
        if goal in (0, 1):
            out[at] = -np.inf if goal == 0 else np.inf
            continue
        low, high = -30.0, 30.0
        for _ in range(60):
            mid = (low + high) / 2
            low, high = (mid, high) if expit(score[at] + mid).mean() < goal else (low, mid)
        out[at] = mid
    return out


def plant(s: Setting, v: Signals, stratum: np.ndarray, large: np.ndarray, real: np.ndarray, pairs: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Fraud and label of every owner. `pairs` are linked owners."""
    score = OWN * v.own + NUMBER * v.number + s.linked * v.linked
    if s.large_apart:
        score = np.where(large, 0, score)
    fraud = rng.random(len(score)) < expit(score + intercepts(score, stratum, real))
    label = fraud & ~(rng.random(len(score)) < s.missed)
    if s.copied:
        touched = np.zeros(len(score), bool)
        touched[pairs[1][fraud[pairs[0]]]] = True
        touched[pairs[0][fraud[pairs[1]]]] = True
        label |= touched & (rng.random(len(score)) < s.copied)
    return fraud.astype(int), label.astype(int)


class Precision:
    """Average precision of one score under many weightings. Ties count as one step, as in scikit-learn."""

    def __init__(self, y: np.ndarray, score: np.ndarray):
        self.order = np.argsort(-score, kind="stable")
        s = score[self.order]
        self.ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
        self.y = y[self.order]

    def __call__(self, weight: np.ndarray) -> float:
        w = weight[self.order]
        hit, seen = np.cumsum(w * self.y)[self.ends], np.cumsum(w)[self.ends]
        return float((np.diff(np.r_[0, hit]) * hit / np.maximum(seen, 1e-12)).sum() / max(hit[-1], 1e-12))


def gain(y: np.ndarray, owner: np.ndarray, p: np.ndarray, q: np.ndarray, rng: np.random.Generator) -> dict[str, list[float]]:
    """Average precision of p minus q, with a 95% interval over resampled owners, counting nodes and counting owners."""
    a, b, names = Precision(y, p), Precision(y, q), np.unique(owner, return_inverse=True)[1]
    size, n = np.bincount(names), names.max() + 1
    times = rng.multinomial(n, np.full(n, 1 / n), RESAMPLES)
    out = {}
    for m, weight in (("every node once", np.ones(len(y))), ("every owner once", 1 / size[names])):
        diff = [a(weight * k[names]) - b(weight * k[names]) for k in times]
        out[m] = [a(weight) - b(weight), *map(float, np.quantile(diff, [0.025, 0.975]))]
    return out


def split_of(t: Task, rows: np.ndarray, owner: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    return splits(t.y[rows], owner, 0.7, seed)["entities held out"] if t.in_time is None else tuple(m[rows] for m in t.in_time[0])


def one(t: Task, seed: int, settings: dict[str, Setting] = SETTINGS) -> list[dict]:
    """All settings on one draw of the signals, the rewiring and the split."""
    rng = np.random.default_rng([seed, 7])
    rows = np.flatnonzero(t.y >= 0)
    owner, n = owners_of(t, rows), owners_of(t, rows).max() + 1
    train, test = split_of(t, rows, owner, seed)
    real = np.zeros(n)
    np.maximum.at(real, owner, t.y[rows])
    size, late = np.bincount(owner), np.zeros(n, int)
    np.maximum.at(late, owner, test.astype(int))
    stratum = np.searchsorted(SIZES, size, side="right") * 2 + late if t.size_classes else late
    large = size >= LARGE
    v = signals(t, rows, owner, rng)
    given = inputs(t, rows, np.random.default_rng([seed, 1]), {})
    if "rewired in strata" in given:
        given["rewired"] = given.pop("rewired in strata")
    of = np.full(len(t.y), -1)
    of[rows] = owner
    pairs = of[t.links]
    pairs = pairs[:, (pairs >= 0).all(axis=0) & (pairs[0] != pairs[1])]
    out = []
    for name, s in settings.items():
        if (s.large_apart and not (large.any() and t.size_classes)) or (s.copied and not pairs.size):  # nothing to set apart, or no two labeled nodes linked
            continue
        fraud, label = (o[owner] for o in plant(s, v, stratum, large, real, pairs, rng))
        known = OWN * v.own + NUMBER * v.number
        best = {"with": known + s.linked * v.linked, "without": known + s.linked * v.linked_expected}
        y, at = label[test], owner[test]
        res = {"setting": name, "seed": seed, "labeled_fraud_test": int(y.sum()), "fraud_owners_test": len(np.unique(at[y == 1]))}
        weigh = {"every node once": np.ones(len(y)), "every owner once": 1 / np.bincount(at)[at]}
        there = {k: Precision(fraud[test], b[at]) for k, b in best.items()}
        res["planted gain"] = {m: there["with"](w) - there["without"](w) for m, w in weigh.items()}
        guess = {k: trees(x, label, train, test, seed) for k, x in given.items() if k != "features" and any(k in pair for pair in GAINS.values())}
        res["auprc"] = {k: {m: Precision(y, g)(w) for m, w in weigh.items()} for k, g in guess.items()}
        res["gain"] = {c: gain(y, at, guess[p], guess[q], np.random.default_rng([seed, 3])) for c, (p, q) in GAINS.items() if p in guess}
        if s.copied or s.missed:
            res["gain on the true fraud"] = {c: gain(fraud[test], at, guess[p], guess[q], np.random.default_rng([seed, 3])) for c, (p, q) in GAINS.items() if p in guess}
        out.append(res)
    return out


def ten(t: Task, seed: int, settings: dict[str, Setting], draws: int = DRAWS) -> list[dict]:
    """The links test as edge_control.py runs it: several draws on the same labels."""
    rng = np.random.default_rng([seed, 7])
    rows = np.flatnonzero(t.y >= 0)
    owner = owners_of(t, rows)
    n, size = owner.max() + 1, np.bincount(owner)
    real, late = np.zeros(n), np.zeros(n, int)
    np.maximum.at(real, owner, t.y[rows])
    if t.in_time is not None:
        np.maximum.at(late, owner, split_of(t, rows, owner, seed)[1].astype(int))
    v = signals(t, rows, owner, rng)
    of = np.full(len(t.y), -1)
    of[rows] = owner
    pairs = of[t.links]
    pairs = pairs[:, (pairs >= 0).all(axis=0) & (pairs[0] != pairs[1])]
    made = {name: plant(s, v, np.searchsorted(SIZES, size, side="right") * 2 + late if t.size_classes else late, size >= LARGE, real, pairs, rng)[1][owner] for name, s in settings.items()}
    each, sums, fixed = {name: [] for name in settings}, {name: {} for name in settings}, {}
    for d in range(draws):
        train, test = split_of(t, rows, owner, 1000 * seed + d)
        given = inputs(t, rows, np.random.default_rng([seed, 1, d]), fixed)
        given = given | {"rewired": given.get("rewired in strata", given["rewired"])}
        at = owner[test]
        weigh = {"every node once": np.ones(len(at)), "every owner once": 1 / np.bincount(at)[at]}
        for name, label in made.items():
            guess = {k: trees(given[k], label, train, test, d) for pair in GAINS.values() for k in pair if k in given}
            exact = {k: Precision(label[test], g) for k, g in guess.items()}
            each[name].append({c: {m: exact[p](w) - exact[q](w) for m, w in weigh.items()} for c, (p, q) in GAINS.items() if p in guess})
            for k, g in guess.items():
                sums[name][k] = sums[name].get(k, 0) + g
    out = []
    for name in settings:
        res = {"setting": name, "seed": seed, "draws": {c: {m: [e[c][m] for e in each[name]] for m in each[name][0][c]} for c in each[name][0]}}
        if t.in_time is not None:
            res["interval"] = {c: gain(made[name][test], at, sums[name][p], sums[name][q], np.random.default_rng([seed, 3])) for c, (p, q) in GAINS.items() if p in sums[name]}
        out.append(res)
    return out


def summary_ten(records: list[dict], largest_false: dict) -> dict:
    """How often each rule claims a gain. `largest_false` are the largest gains of the first run with nothing in the links."""
    out = {}
    for name in dict.fromkeys(r["setting"] for r in records):
        rs = [r for r in records if r["setting"] == name]
        out[name] = {"plants": len(rs)}
        for c, by in rs[0]["draws"].items():
            for m in by:
                draws = np.array([r["draws"][c][m] for r in rs])
                every = draws.min(axis=1) > 0
                middle = np.median(draws, axis=1)
                got = {"gain": [float(np.median(middle)), float(middle.min()), float(middle.max())], "every draw above zero": int(every.sum())}
                if "interval" in rs[0]:
                    above = np.array([r["interval"][c][m][1] > 0 for r in rs])
                    got |= {"interval above zero": int(above.sum()), "both": int((every & above).sum())}
                got["median beyond the largest false gain"] = int((middle > largest_false[c][m]).sum())
                out[name][f"{c}; {m}"] = got
    return out


def summary(records: list[dict]) -> dict:
    out = {}
    for name in dict.fromkeys(r["setting"] for r in records):
        rs = [r for r in records if r["setting"] == name]
        spread = lambda a: [float(np.median(a)), float(np.min(a)), float(np.max(a))]
        out[name] = {"plants": len(rs), "planted gain": {m: spread([r["planted gain"][m] for r in rs]) for m in rs[0]["planted gain"]}}
        for kind in ("gain", "gain on the true fraud"):
            if kind in rs[0]:
                out[name][kind] = {c: {m: {"gain": spread([r[kind][c][m][0] for r in rs]), "claimed": int(sum(r[kind][c][m][1] > 0 for r in rs))} for m in by} for c, by in rs[0][kind].items()}
    return out


def _start(graph: str, source: str, mode: str = "one") -> None:
    global T
    T = next(iter(GRAPHS[graph](source).values()))  # the first task is the one to quote
    if mode == "held_out":
        T.in_time = None


def _job(seed: int) -> list[dict]:
    return one(T, seed)


def _job_ten(seed: int) -> list[dict]:
    return ten(T, seed, {k: SETTINGS[k] for k in ("nothing in the links", "strong")})


def main(graph: str, source: str, plants: str = str(PLANTS), mode: str = "one") -> None:
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
    job, seeds = (_job, range(int(plants))) if mode != "ten" else (_job_ten, range(FIRST_FRESH, FIRST_FRESH + int(plants)))
    records = []
    # new processes, not copies of this one: copies would not see the number of threads set above
    with ProcessPoolExecutor(WORKERS, get_context("spawn"), initializer=_start, initargs=(graph, source, mode)) as pool:
        for i, r in enumerate(pool.map(job, seeds)):
            records += r
            print(f"plant {i + 1} of {plants}", file=sys.stderr, flush=True)
    if mode != "ten":
        short = summary(records)
    else:
        first = json.loads((Path("results/planted") / f"{graph}.json").read_text())["summary"]["nothing in the links"]["gain"]
        short = summary_ten(records, {c: {m: g["gain"][2] for m, g in by.items()} for c, by in first.items()})
    res = {"summary": short, "records": records}
    out = Path("results/planted") / {"one": f"{graph}.json", "ten": f"{graph}_ten_draws.json", "held_out": f"{graph}_owners_held_out.json"}[mode]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, allow_nan=False) + "\n")
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
