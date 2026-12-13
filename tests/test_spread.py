"""The point of these tests: nothing from after the moment of scoring may reach a model."""
import copy

import numpy as np
import pytest

from benchmark.datasets.figraph import FiGraph, MAYBE_NOT_AS_OF
from benchmark.temporal.spread import EVENT_NAMES, build, past_events, rewire, split

COMPANIES, YEARS = 60, range(2014, 2023)


@pytest.fixture
def graph():
    rng = np.random.default_rng(0)
    group = np.tile(np.arange(COMPANIES), len(YEARS))
    time = np.repeat(np.array(YEARS), COMPANIES)
    links = 400
    return FiGraph(
        x=rng.normal(size=(len(group), 5)).astype(np.float32),
        feature_names=np.array(["a", "b", "c", "d", MAYBE_NOT_AS_OF[0]]),
        industry=np.array(["C27", "K70"])[group % 2],
        y=(rng.random(len(group)) < 0.05).astype(np.int8),
        node_time=time,
        group=group,
        edge_index=rng.integers(0, COMPANIES + 20, size=(2, links)),  # the last 20 entities are not companies
        edge_time=rng.choice(np.array(YEARS), links),
        edge_type=rng.integers(0, 4, links),
        entity_names=np.array([f"L{i}" for i in range(COMPANIES)] + [f"U{i}" for i in range(20)]),
    )


def inputs(g, year, delay):
    s = build(g)
    train, test = split(s, year, delay)
    x = np.hstack([s.own, s.links, s.neighbours, past_events(s, delay)])
    key = lambda rows: {(int(s.year[i]), int(s.company[i])): x[i] for i in rows}
    return key(train), {(int(s.year[i]), int(s.company[i])): int(s.target[i]) for i in train}, key(test)


def same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[k], b[k], equal_nan=True) for k in a)


@pytest.mark.parametrize("delay", [0, 1, 2])
def test_unknown_labels_change_nothing(graph, delay):
    year = 2019
    other = copy.deepcopy(graph)
    late = other.node_time > year - delay
    other.y[late] = 1 - other.y[late]
    train, target, test = inputs(graph, year, delay)
    train2, target2, test2 = inputs(other, year, delay)
    assert len(train) > 0 and same(train, train2) and target == target2
    both = test.keys() & test2.keys()  # who still counts as unlabeled does depend on the final labels
    assert all(np.array_equal(test[k], test2[k], equal_nan=True) for k in both)


def test_later_features_and_links_change_nothing(graph):
    year = 2019
    other = copy.deepcopy(graph)
    other.x[other.node_time > year] += 5 * np.random.default_rng(1).normal(size=other.x[other.node_time > year].shape)
    other.edge_index[:, other.edge_time > year] = 0
    a, b = inputs(graph, year, 1), inputs(other, year, 1)
    assert same(a[0], b[0]) and a[1] == b[1] and same(a[2], b[2])


def test_rows_are_first_labels_only(graph):
    s = build(graph)
    for year, company in zip(s.year, s.company):
        mine = (graph.group == company) & (graph.node_time <= year)
        assert graph.y[mine].sum() == 0


def test_features_that_may_not_be_as_of_are_left_out(graph):
    assert build(graph).own.shape[1] == 4 + 2  # four of five features, two industries


def test_events_by_hand(graph):
    g = copy.deepcopy(graph)
    g.y[:] = 0
    g.edge_index, g.edge_time, g.edge_type = np.array([[0, 2], [1, 60]]), np.array([2018, 2018]), np.array([1, 1])
    g.edge_index = np.hstack([g.edge_index, [[3], [60]]])  # 0-1 directly; 2 and 3 through entity 60
    g.edge_time, g.edge_type = np.array([2018] * 3), np.array([1, 1, 2])  # 2-60 investment, 3-60 related-party
    g.y[(g.group == 1) & (g.node_time == 2016)] = 1
    s = build(g)
    row = np.flatnonzero((s.year == 2018) & (s.company == 0))[0]
    at = {n: i for i, n in enumerate(EVENT_NAMES)}
    assert past_events(s, 2)[row, at["share_direct"]] == 1 and past_events(s, 2)[row, at["years_since_last"]] == 2
    assert past_events(s, 3)[row].tolist()[:-1] == [0] * 8  # not known yet
    two = np.flatnonzero((s.year == 2018) & (s.company == 2))[0]
    assert len(s.linked[two]["any"]) == 0  # joined to 3 only by links of different types


def test_rewiring_keeps_each_stratum(graph):
    s = build(graph)
    e = np.nan_to_num(past_events(s, 0))
    r = rewire(e, s.stratum, np.random.default_rng(0))
    assert not np.array_equal(e, r)
    for k in np.unique(s.stratum):
        a, b = e[s.stratum == k], r[s.stratum == k]
        assert np.array_equal(a[np.lexsort(a.T)], b[np.lexsort(b.T)])
