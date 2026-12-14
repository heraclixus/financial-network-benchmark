import numpy as np
import pytest

from benchmark.diagnostics.entities import joined, lookup, rebuild_transactions
from benchmark.diagnostics.holdout import splits
from benchmark.diagnostics.labels import direction, neighbor_labels
from benchmark.diagnostics.rules import best_threshold, single_columns


def test_neighbor_labels_by_hand():
    # pairs: 0-1 (1,1), 1-2 (1,0), 2-3 (0,0), 3-4 (0,unknown); 0-1 is stored in both directions and 2 has a self-link
    edges = np.array([[0, 1, 1, 2, 3, 2], [1, 0, 2, 3, 4, 2]])
    got = neighbor_labels(edges, np.array([1, 1, 0, 0, -1]))
    assert (got["pairs_11"], got["pairs_10"], got["pairs_00"]) == (1, 1, 1)
    assert got["p_given_1"] == pytest.approx(2 / 3)
    assert got["p_given_0"] == pytest.approx(1 / 3)
    assert got["adjusted_homophily"] == pytest.approx((2 / 3 - 1 / 2) / (1 / 2))


def test_direction_counts_distinct_links_each_way():
    edges = np.array([[0, 0, 1, 1, 2], [1, 1, 0, 3, 0]])
    assert direction(edges, np.array([1, 0, 0, -1])) == {"positive_to_normal": 1, "normal_to_positive": 2}


def test_neighbor_labels_extremes():
    same = neighbor_labels(np.array([[0, 2], [1, 3]]), np.array([1, 1, 0, 0]))
    assert same["adjusted_homophily"] == pytest.approx(1) and same["label_informativeness"] == pytest.approx(1)
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    none = neighbor_labels(rng.integers(0, 2000, (2, 40000)), y)
    assert abs(none["adjusted_homophily"]) < 0.02 and none["label_informativeness"] < 0.001


def test_best_threshold_does_not_split_ties():
    f1, t = best_threshold(np.array([1.0, 1.0, 1.0, 0.0]), np.array([1, 0, 0, 0]))
    assert f1 == pytest.approx(0.5) and t == 1.0


def test_single_columns_finds_the_rule_in_either_direction():
    rng = np.random.default_rng(0)
    y = (rng.random(1000) < 0.1).astype(int)
    noise, low = rng.random(1000), np.where(y == 1, -1.0, rng.random(1000))
    low[np.flatnonzero(y == 0)[0]] = np.nan
    got = single_columns(np.column_stack([noise, low]), y, ["noise", "low"])
    assert got.column[0] == "low" and got.positive_is[0] == "low"
    assert got.auroc[0] == pytest.approx(1) and got.f1[0] == pytest.approx(1)
    assert got.f1_rule[0] == "<= -1"
    assert got.auroc[1] < 0.6


def test_single_columns_sees_that_missing_is_the_signal():
    y = np.array([1] * 20 + [0] * 80)
    v = np.where(y == 1, np.nan, np.arange(100.0))
    got = single_columns(v[:, None], y, ["v"])
    assert got.auroc[0] == pytest.approx(1) and "missing" in got.positive_is[0]
    assert got.f1[0] == pytest.approx(1) and got.f1_rule[0] == "missing"


def test_transactions_and_wallets_are_rebuilt():
    # two transactions of the same shape in the same block, back to back: {0, 1} pay {5, 6}, then {2, 3} pay {6, 7}
    rows = [(a, b) for a in (0, 1) for b in (5, 6)] + [(a, b) for a in (2, 3) for b in (6, 7)]
    edges = np.array(rows).T
    shape = np.tile([2, 2, 100], (8, 1))
    tx = rebuild_transactions(edges, shape, edges[0] + 0.5, np.array([9, 8, 9, 8, 7, 6, 7, 6.0]))
    assert len(set(tx[:4])) == 1 and len(set(tx[4:])) == 1 and tx[0] != tx[4]
    wallet = joined(edges[0], tx, 8)
    assert wallet[0] == wallet[1] and wallet[2] == wallet[3] and wallet[0] != wallet[2]
    assert len(set(wallet[[4, 5, 6, 7]])) == 4


def test_lookup_uses_known_labels_only():
    y = np.array([1, 1, 0, 0, 1])
    known = np.array([True, False, True, False, False])
    score, reached = lookup(np.arange(5), np.array([7, 7, 8, 8, 9]), y, known)
    assert score.tolist() == [1, 1, 0, 0, 0.5] and reached.tolist() == [True, True, True, True, False]


def test_lookup_takes_the_worst_group():
    y, known = np.array([1, 0, 0]), np.array([True, True, False])
    score, _ = lookup(np.array([0, 1, 2, 2]), np.array([0, 1, 0, 1]), y, known)
    assert score[2] == 1


def test_held_out_entities_do_not_cross_the_split():
    rng = np.random.default_rng(0)
    entity, y = rng.integers(0, 50, 1000), rng.integers(-1, 2, 1000)
    for name, (train, test) in splits(y, entity, 0.5, 3).items():
        assert not (train & test).any() and ((train | test) == (y >= 0)).all()
        if name == "entities held out":
            assert not set(entity[train]) & set(entity[test])
