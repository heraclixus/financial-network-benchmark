import numpy as np

from benchmark.metrics.ranking import evaluate, top_share


def test_top_share_by_hand():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    score = np.arange(10, 0, -1)
    assert top_share(y, score, 0.2) == (0.5, 0.5)


def test_ties_are_split_in_expectation():
    y = np.array([1, 1, 0, 0])
    precision, recall = top_share(y, np.zeros(4), 0.5)
    assert precision == 0.5 and recall == 0.5


def test_constant_score_is_chance():
    y = np.array([0] * 90 + [1] * 10)
    m = evaluate(y, np.zeros(100))
    assert m["auroc"] == 0.5 and abs(m["auprc"] - 0.1) < 1e-9
