"""Task B1: a company had no fraud label so far. Does it get its first one next year? (DESIGN.md 7.1, 7.3)

Everything here is indexed by the end of a year t, the moment of scoring:
- features and links are those of year t or earlier;
- labels, the linked companies' included, are known for years up to t - delay;
- training rows are therefore those whose target year is at most t - delay, and a training row of year s sees
  linked companies' labels up to s - delay, exactly as a test row of year t sees them up to t - delay.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from benchmark.datasets.figraph import LINK_TYPES, MAYBE_NOT_AS_OF, FiGraph

MAX_LINKS = 20  # an entity with more links than this does not count as joining its companies
KINDS = ("any", "investment", "related", "direct")  # auditor links are left out of all of them
NEVER = 9999


@dataclass
class Spread:
    """One row per company and year in which it was still without a label and is listed the year after."""

    year: np.ndarray
    company: np.ndarray
    target: np.ndarray  # first label in year + 1
    own: np.ndarray  # within-year percentile ranks, industry indicators
    links: np.ndarray  # how many links and linked companies
    neighbours: np.ndarray  # mean ranks of the linked companies
    stratum: np.ndarray  # year, industry and number of linked companies, for rewiring
    linked: list[dict[str, np.ndarray]]  # linked companies by kind
    labeled_years: dict[int, np.ndarray]  # all years with a label, by company


def linked_companies(g: FiGraph, year: int) -> dict[str, dict[int, set[int]]]:
    """Companies joined directly, or through one entity with at most MAX_LINKS links of that type."""
    companies = set(g.group[g.node_time == year].tolist())
    out: dict[str, dict[int, set[int]]] = {k: defaultdict(set) for k in KINDS}
    for code, name in enumerate(LINK_TYPES):
        if name == "Audit":
            continue
        kinds = ["any"] + {"Investment": ["investment"], "Related-party transaction": ["related"]}.get(name, [])
        adjacent = defaultdict(set)
        for u, v in g.edge_index[:, (g.edge_time == year) & (g.edge_type == code)].T.tolist():
            if u != v:
                adjacent[u].add(v)
                adjacent[v].add(u)
        for node, others in adjacent.items():
            members = [v for v in others if v in companies]
            if node in companies:
                for k in kinds + ["direct"]:
                    out[k][node].update(members)
            elif len(others) <= MAX_LINKS:
                for c in members:
                    for k in kinds:
                        out[k][c].update(members)
    for by_company in out.values():
        for c, s in by_company.items():
            s.discard(c)
    return out


def build(g: FiGraph) -> Spread:
    keep = ~np.isin(g.feature_names, MAYBE_NOT_AS_OF)
    ranks = pd.DataFrame(g.x[:, keep]).groupby(g.node_time).rank(pct=True).to_numpy(np.float32)
    letter = np.array([s[:1] for s in g.industry])
    sectors = np.unique(letter)
    row_of = {(int(y), int(c)): i for i, (y, c) in enumerate(zip(g.node_time, g.group))}
    labeled = defaultdict(list)
    for c, y in sorted(zip(g.group[g.y == 1].tolist(), g.node_time[g.y == 1].tolist())):
        labeled[c].append(y)
    labeled_years = {c: np.array(v) for c, v in labeled.items()}

    rows, linked, links, neighbours = [], [], [], []
    for year in np.unique(g.node_time)[:-1].tolist():
        of_year = linked_companies(g, year)
        here = g.edge_time == year
        degree = np.stack(
            [
                np.bincount(g.edge_index[:, here & (g.edge_type == t)].ravel(), minlength=len(g.entity_names))
                for t in range(len(LINK_TYPES))
            ],
            axis=1,
        )
        for i in np.flatnonzero(g.node_time == year).tolist():
            c = int(g.group[i])
            after = row_of.get((year + 1, c))
            if after is None or (c in labeled_years and labeled_years[c][0] <= year):
                continue
            sets = {k: np.array(sorted(of_year[k].get(c, ())), dtype=int) for k in KINDS}
            rows.append((year, c, int(g.y[after]), i))
            linked.append(sets)
            links.append(np.concatenate([np.log1p([len(sets[k]) for k in KINDS]), np.log1p(degree[c])]))
            around = [row_of[year, o] for o in sets["any"].tolist()]
            neighbours.append(_mean(ranks[around]))
    year, company, target, at = (np.array(v) for v in zip(*rows))
    size = np.array([len(s["any"]) for s in linked])
    band = np.floor(np.log2(size + 1)).astype(int)
    stratum = pd.factorize(pd.Series([f"{a}|{b}|{c}" for a, b, c in zip(year, letter[at], band)]))[0]
    own = np.hstack([ranks[at], (letter[at][:, None] == sectors[None, :]).astype(np.float32)])
    return Spread(
        year, company, target, own, np.array(links, np.float32), np.array(neighbours, np.float32), stratum, linked, labeled_years
    )


def _mean(a: np.ndarray) -> np.ndarray:
    seen = ~np.isnan(a)
    n = seen.sum(0)
    return np.where(n > 0, np.where(seen, a, 0).sum(0) / np.maximum(n, 1), np.nan)


EVENT_NAMES = [f"{what}_{k}" for k in KINDS for what in ("count", "share")] + ["years_since_last"]


def past_events(s: Spread, delay: int) -> np.ndarray:
    """What is known at the end of each row's year about labels of the linked companies."""
    out = np.zeros((len(s.year), len(EVENT_NAMES)), np.float32)
    for i, (year, sets) in enumerate(zip(s.year.tolist(), s.linked)):
        known, last = year - delay, -NEVER
        for j, k in enumerate(KINDS):
            hits = 0
            for c in sets[k].tolist():
                years = s.labeled_years.get(c)
                if years is not None and years[0] <= known:
                    hits += 1
                    last = max(last, int(years[years <= known][-1]))
            out[i, 2 * j] = np.log1p(hits)
            out[i, 2 * j + 1] = hits / len(sets[k]) if len(sets[k]) else 0.0
        out[i, -1] = year - last if last > 0 else np.nan
    return out


def rewire(events: np.ndarray, stratum: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Give each company the linked companies' events of another one: same year, industry, number of links."""
    out = events.copy()
    order = np.argsort(stratum, kind="stable")
    for block in np.split(order, np.flatnonzero(np.diff(stratum[order])) + 1):
        out[block] = events[rng.permutation(block)]
    return out


def split(s: Spread, year: int, delay: int) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers for training and for scoring at the end of `year`."""
    return np.flatnonzero(s.year + 1 <= year - delay), np.flatnonzero(s.year == year)
