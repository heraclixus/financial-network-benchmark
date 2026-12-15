import numpy as np
import pytest

from benchmark.methods.yardsticks import LEARNERS, Inputs, learn, propagate, reference
from benchmark.metrics.ranking import evaluate_all, recall_at_fpr
from benchmark.protocols.graphs import Graph
from benchmark.protocols.labels import FINE, MAIN, owners_part, pool, reveal, test_nodes as held_out, unconfirmed


def graph(timed=True, n=6000, seed=0, **more):
    """Twenty periods, owners of several nodes, 15% fraud that shows in the first feature, some nodes unlabeled."""
    rng = np.random.default_rng(seed)
    owner = np.where(rng.random(n) < 0.5, np.arange(n), rng.integers(0, 200, n))
    y = (rng.random(n) < 0.15)[owner].astype(int)
    x = rng.normal(size=(n, 4)).astype(np.float32)
    x[:, 0] += y
    y = np.where(rng.random(n) < 0.2, -1, y)
    links = rng.integers(0, n, (2, 2 * n))
    when = rng.integers(0, 20, n)
    time = dict(known=when, split=12, after=(y >= 0) & (when > 12), delay=3, test_share=0.5, sources=("R", "N", "T", "T+d")) if timed else {}
    return Graph("made up", x, links[:, links[0] != links[1]], True, y, owner, **time, **more)


SOURCES = ("R", "N", "T", "T+d")


@pytest.mark.parametrize("source", SOURCES)
@pytest.mark.parametrize("budget", MAIN[1:] + FINE)
def test_no_test_label_is_ever_revealed(source, budget):
    g = graph()
    test = held_out(g)
    for draw in range(5):
        nodes = reveal(g, source, budget, test, draw)
        assert len(set(nodes)) == len(nodes) > 0 and not test[nodes].any() and (g.y[nodes] >= 0).all()
        assert (nodes == reveal(g, source, budget, test, draw)).all()
        if budget[0] == "L1+":
            assert (g.y[nodes] == 1).all() and len(nodes) == budget[1]
        else:
            assert len(nodes) == min(round(budget[1] * (g.y >= 0).sum()), pool(g, source, test).sum())
    assert set(reveal(g, source, budget, test, 0)) != set(reveal(g, source, budget, test, 1)) or len(nodes) == pool(g, source, test).sum()


def test_no_owner_on_both_sides_under_random_sources():
    for timed in (True, False):
        g = graph(timed)
        test = held_out(g)
        for source in ("R", "N"):
            assert not set(g.owner[test]) & set(g.owner[pool(g, source, test)])


def test_no_revealed_neighbor_under_n():
    g = graph()
    test, may = held_out(g), pool(g, "N", held_out(g))
    assert may.any() and not (may[g.links[0]] & test[g.links[1]]).any() and not (may[g.links[1]] & test[g.links[0]]).any()
    assert (pool(g, "R", test)[g.links[0]] & test[g.links[1]]).any()


def test_time_order_and_delay():
    g = graph()
    test = held_out(g)
    assert (g.known[test] > 12).all()
    assert g.known[pool(g, "T", test)].max() == 12 and g.known[pool(g, "T+d", test)].max() == 9
    assert (g.known[pool(g, "R", test)] > 12).any()  # the same-period pool is for R and N only
    assert (g.known[unconfirmed(g, "T", test, np.zeros(0, int), 0)] <= 12).all()


def test_the_test_set_is_fixed_unless_asked():
    g = graph(False)
    assert (held_out(g, 0) == held_out(g, 3)).all()
    g.redraw_test = True
    assert (held_out(g, 0) != held_out(g, 3)).any()
    labeled = g.y >= 0
    assert 0.35 < held_out(g)[labeled].mean() < 0.5 and abs(g.y[held_out(g)].mean() - g.y[labeled].mean()) < 0.04


def test_whole_owners_are_taken():
    g = graph(False)
    labeled = g.y >= 0
    part = owners_part(g.y, g.owner, labeled, 0.4, np.random.default_rng(0))
    for o in np.unique(g.owner[part]):
        assert part[labeled & (g.owner == o)].all()


def test_unconfirmed_nodes_are_neither_tested_nor_revealed():
    g = graph()
    test, nodes = held_out(g), reveal(g, "R", ("L1+", 10), held_out(g), 0)
    others = unconfirmed(g, "R", test, nodes, 0, 500)
    assert len(others) == 500 and not test[others].any() and not set(others) & set(nodes)


def test_metrics_by_hand():
    y, score = np.r_[np.ones(4), np.zeros(96)], np.r_[10, 9, 1, 0, np.linspace(8, 2, 96)]
    assert recall_at_fpr(y, score) == pytest.approx(0.5)
    m = evaluate_all(y, score, np.arange(100))
    assert m["precision_top1pct"] == 1 and m["recall_top1pct"] == m["recall_top1pct_ceiling"] == 0.25 and "auprc_by_owner" not in m
    # 100 unlabeled nodes of which two are scored, each standing for 50; the top 1% of 200 is two nodes, both labeled
    assert evaluate_all(y, score, np.arange(100), np.array([-1.0, -2.0]), 50)["unlabeled_in_top1pct"] == 0
    assert evaluate_all(y, score, np.arange(100), np.array([99.0, 98.0]), 1)["unlabeled_in_top1pct"] == 1
    assert "auprc_by_owner" in evaluate_all(y, score, np.arange(100) // 2)


def test_propagation_by_hand():
    # 0 - 1 - 2   3 - 4   5: fraud at 0, normal at 3, nothing reaches 5
    g = Graph("chain", np.zeros((6, 1), np.float32), np.array([[0, 1, 3], [1, 2, 4]]), False, np.array([1, -1, -1, 0, -1, -1]), np.arange(6))
    s = propagate(Inputs(g), 6, np.array([0, 3]), np.array([1, 0]), True)
    assert s[0] > 0.99 and s[1] > 0.99 and s[2] > 0.99 and s[3] < 0.01 and s[4] < 0.01 and s[5] == pytest.approx(0.5)
    only = propagate(Inputs(g), 6, np.array([0]), np.array([1]), False)
    assert only[0] > only[1] > only[2] > 0 and only[3] == only[5] == 0


def test_methods_learn_what_is_there():
    g = graph()
    test, inp = held_out(g), Inputs(g)
    nodes = reveal(g, "T", ("L2", 0.6), test, 0)
    at = np.flatnonzero(test)
    for method in LEARNERS:
        assert evaluate_all(g.y[at], learn(inp, method, nodes, g.y[nodes], at, 0, 2), g.owner[at])["auroc"] > 0.6, method
    assert len(reference(inp, at, 0, 2)) == len(at)


def test_inputs_never_see_a_label():
    g = graph()
    before = [p.copy() for p in Inputs(g).parts["graph"]]
    g.y = -np.ones_like(g.y)
    assert all((a == b).all() for a, b in zip(before, Inputs(g).parts["graph"]))
