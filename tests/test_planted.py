import numpy as np
from sklearn.metrics import average_precision_score

from benchmark.diagnostics.edge_control import Task
from benchmark.diagnostics.planted import Precision, Setting, Signals, gain, intercepts, one, plant, signals, summary_ten, ten


def graph(seed=0, n=3000, owners=1500):
    """Links and features without any label signal; some owners hold many nodes."""
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, n, (2, 4 * n))
    owner = np.where(np.arange(n) < owners, np.arange(n), rng.integers(0, 60, n))
    y = (rng.random(owners) < 0.2).astype(int)[owner]
    return Task(rng.normal(size=(n, 8)).astype(np.float32), y, np.stack([a, b])[:, a != b], directed=True, owner=owner)


def test_precision_is_that_of_scikit_learn():
    rng = np.random.default_rng(0)
    y, score, w = rng.integers(0, 2, 500), rng.integers(0, 40, 500) / 40, rng.random(500) * rng.integers(0, 3, 500)
    assert abs(Precision(y, score)(w) - average_precision_score(y, score, sample_weight=w)) < 1e-12


def test_intercepts_keep_the_real_number():
    rng = np.random.default_rng(1)
    score, stratum, real = rng.normal(size=5000), rng.integers(0, 3, 5000), rng.random(5000) < 0.1
    real[stratum == 2] = False
    chance = 1 / (1 + np.exp(-(score + intercepts(score, stratum, real))))
    for s in range(3):
        assert abs(chance[stratum == s].sum() - real[stratum == s].sum()) < 1e-3


def test_the_linked_signal_does_not_know_the_number_of_links():
    t = graph()
    v = signals(t, np.arange(len(t.y)), t.owner, np.random.default_rng(0))
    assert abs(np.corrcoef(v.linked, v.number)[0, 1]) < 0.03
    assert abs(np.corrcoef(v.linked, v.own)[0, 1]) < 0.1


def test_labels_are_made_as_the_setting_says():
    rng, n = np.random.default_rng(2), 20000
    v = Signals(*rng.normal(size=(3, n)), np.zeros(n))
    real, flat, small = rng.random(n) < 0.2, np.zeros(n, int), np.zeros(n, bool)
    pairs = rng.integers(0, n, (2, 3 * n))
    draw = lambda s, large=small: plant(s, v, flat, large, real, pairs, np.random.default_rng(5))
    fraud, label = draw(Setting())
    assert (fraud == label).all() and abs(np.corrcoef(fraud, v.linked)[0, 1]) < 0.03 < np.corrcoef(fraud, v.own)[0, 1]
    assert np.corrcoef(draw(Setting(linked=1.0))[0], v.linked)[0, 1] > 0.2
    fraud, label = draw(Setting(missed=0.3))
    assert (label <= fraud).all() and abs(1 - label.sum() / fraud.sum() - 0.3) < 0.03
    fraud, label = draw(Setting(copied=0.3))
    near = np.zeros(n, bool)
    near[pairs[1][fraud[pairs[0]] == 1]] = near[pairs[0][fraud[pairs[1]] == 1]] = True
    assert (label >= fraud).all() and near[(label == 1) & (fraud == 0)].all() and label.sum() > 1.2 * fraud.sum()
    large = np.arange(n) < 5000
    fraud, _ = draw(Setting(linked=1.0, large_apart=True), large)
    assert abs(np.corrcoef(fraud[large], v.linked[large])[0, 1]) < 0.05


def test_gain_of_a_score_over_itself_is_zero():
    rng = np.random.default_rng(3)
    y, p, owner = rng.integers(0, 2, 400), rng.random(400), rng.integers(0, 100, 400)
    assert all(v == [0, 0, 0] for v in gain(y, owner, p, p, rng).values())


def test_planted_links_are_found_and_absent_ones_are_not():
    settings = {"none": Setting(), "strong": Setting(linked=3.0)}
    none, strong = one(graph(n=6000, owners=5000), 0, settings)
    c, m = "who is linked, between owners", "every owner once"
    assert none["planted gain"][m] == 0 and strong["planted gain"][m] > 0.1
    assert none["gain"][c][m][1] < 0.02 and strong["gain"][c][m][1] > 0


def test_ten_draws_of_the_same_plant():
    t = graph(n=4000, owners=3000)
    late = t.owner % 10 >= 7
    t.in_time = [(~late, late)]
    records = [r for seed in (0, 1) for r in ten(t, seed, {"none": Setting(), "strong": Setting(linked=3.0)}, draws=3)]
    c, m = "who is linked, between owners", "every owner once"
    assert all(len(r["draws"][c][m]) == 3 and len(set(r["draws"][c][m])) > 1 for r in records)
    low = {k: {n: 0.05 for n in ("every node once", m)} for k in ("who is linked", c)}
    got = summary_ten(records, low)
    strong, none = got["strong"][f"{c}; {m}"], got["none"][f"{c}; {m}"]
    assert strong["both"] == strong["median beyond the largest false gain"] == 2
    assert none["median beyond the largest false gain"] == 0 and none["both"] <= min(none["interval above zero"], none["every draw above zero"])
