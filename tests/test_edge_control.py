import numpy as np

from benchmark.diagnostics.edge_control import Task, measure, rewire_links, run
from benchmark.diagnostics.holdout import neighbor_means


def links(rng, n=300, e=3000):
    a = rng.integers(0, n, (2, e))
    return a[:, a[0] != a[1]]


def test_rewiring_keeps_every_number_of_links():
    rng = np.random.default_rng(0)
    e = links(rng)
    stratum = rng.integers(0, 4, e.shape[1])
    for s in (None, stratum):
        new = rewire_links(e, True, s, rng)
        assert new.shape == e.shape and (new[0] != new[1]).all() and (new != e).any()
        for side in (0, 1):
            assert (np.bincount(new[side], minlength=300) == np.bincount(e[side], minlength=300)).all()
    both = rewire_links(e, False, None, rng)
    assert (np.bincount(both.ravel(), minlength=300) == np.bincount(e.ravel(), minlength=300)).all()


def test_rewiring_stays_within_strata():
    rng = np.random.default_rng(1)
    e = links(rng)
    stratum = rng.integers(0, 4, e.shape[1])
    new = rewire_links(e, True, stratum, rng)
    for s in range(4):
        assert (np.sort(new[1][stratum == s]) == np.sort(e[1][stratum == s])).all()


def test_links_to_oneself_are_dropped_when_there_is_no_way_out():
    new = rewire_links(np.array([[0, 1], [1, 0]]), True, np.array([0, 1]), np.random.default_rng(0))
    assert new.tolist() == [[0, 1], [1, 0]]
    stuck = rewire_links(np.array([[0, 0], [1, 1]]), False, None, np.random.default_rng(3))
    assert (stuck[0] != stuck[1]).all()


def test_neighbor_means_by_hand():
    x = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], np.float32)
    got = neighbor_means(x, np.array([[0, 2], [1, 0]]))
    assert got.tolist() == [[4.0, 5.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]]
    assert neighbor_means(x, np.array([[0, 2], [1, 0]]), np.array([0])).tolist() == [[4.0, 5.0]]


def made_up(real: bool, seed: int = 0) -> Task:
    """Positives are linked to nodes with a high first feature. With real=False the links are drawn without regard to it."""
    rng = np.random.default_rng(seed)
    n = 4000
    x = rng.normal(size=(n, 3)).astype(np.float32)
    y = (rng.random(n) < 0.2).astype(int)
    a, high = np.repeat(np.arange(n), 4), np.flatnonzero(x[:, 0] > 0.5)
    b = rng.integers(0, n, len(a))
    if real:
        b = np.where((y[a] == 1) & (rng.random(len(a)) < 0.6), rng.choice(high, len(a)), b)
    keep = a != b
    return Task(x, y, np.stack([a, b])[:, keep], directed=True, draws=4)


def test_the_control_finds_links_that_matter_and_only_those():
    found = run(made_up(True))["splits"]["random"]["gains"]["who is linked"]["auprc"]
    assert found["draws"][1] > 0.1 and found["draws_above_zero"] == 4
    nothing = run(made_up(False))["splits"]["random"]["gains"]["who is linked"]["auprc"]
    assert abs(nothing["draws"][0]) < 0.03


def test_every_owner_counts_once():
    # one owner with 100 nodes found, one owner with a single node missed, one normal owner in between
    y = np.r_[np.ones(101, int), 0]
    score, owner = np.r_[np.full(100, 3.0), 1.0, 2.0], np.r_[np.zeros(100, int), 1, 2]
    got = measure(y, score, owner)
    assert got["auprc"] > 0.99
    assert abs(got["auprc_by_owner"] - (0.5 * 1 + 0.5 * 2 / 3)) < 1e-9


def test_time_order_resamples_owners():
    t = made_up(True)
    t.owner = np.repeat(np.arange(1000), 4)
    late = np.arange(4000) >= 2400
    t.in_time, t.draws = [(~late, late)], 2
    got = run(t)["splits"]["time order"]["gains"]["who is linked"]
    for m in ("auprc", "auroc", "auprc_by_owner"):
        low, high = got[m]["resampled_owners_95"]
        assert 0 < low < high
