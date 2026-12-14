import numpy as np
import pandas as pd
import pytest

from benchmark.datasets.usdt_freezes import AROUND, DAY, FEATURES, MONEY, NORMAL, NUMBER, ONE, WINDOW, Freezes, convert, load, time_order

duckdb = pytest.importorskip("duckdb")


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    """3,000 wallets over 400 days, 40 frozen. Wallet 0 is a hub, and cases of four are frozen in one block and pay each other."""
    folder, rng = tmp_path_factory.mktemp("usdt"), np.random.default_rng(0)
    name = np.array([f"{v:040x}" for v in rng.choice(2**60, 3000, replace=False)])
    a, b = rng.integers(0, 3000, (2, 20000))
    b = np.where(rng.random(len(b)) < 0.1, 0, b)
    block, usdt = rng.integers(0, 400 * DAY, len(a)), 10 ** rng.uniform(-1, 6, len(a))
    cases = rng.choice(np.arange(1, 3000), 40, replace=False).reshape(10, 4)
    when = np.sort(rng.integers(150 * DAY, 390 * DAY, 10))
    ring = [(when[c] - rng.integers(1, 20) * DAY, cases[c, i], cases[c, (i + 1) % 4], 500.0) for c in range(10) for i in range(4)]
    t = pd.DataFrame({"block": np.r_[block, [r[0] for r in ring]], "a": np.r_[a, [r[1] for r in ring]], "b": np.r_[b, [r[2] for r in ring]], "usdt": np.r_[usdt, [r[3] for r in ring]]})
    t["amount"], t["a"], t["b"] = (t.usdt * ONE).astype(np.int64), name[t.a], name[t.b]
    (folder / "t").mkdir()
    duckdb.connect().execute("CREATE TABLE x AS SELECT block, a, b, amount FROM t").execute(f"COPY x TO '{folder}/t/x.parquet' (FORMAT parquet)")
    ev = pd.DataFrame([("AddedBlackList", "0x" + name[w].upper(), when[c]) for c in range(10) for w in cases[c]] + [("RemovedBlackList", "0x" + name[cases[0, 0]], when[0] + 9)],
                      columns=["event", "address", "blockNumber"])
    ev.to_csv(folder / "ev.csv", index=False)
    out = convert(str(folder / "t"), str(folder / "ev.csv"), folder / "out.npz", threads=2, memory="2GB", pool="true", small=1, checked=False)  # everybody shares somebody here
    t = t[(t.amount >= ONE) & (t.a != t.b)].assign(usdt=lambda d: d.amount / ONE)
    return load(out), t, {name[w]: when[c] for c in range(10) for w in cases[c]}


def test_rows_by_hand(made_up):
    g, t, frozen = made_up
    for i in np.random.default_rng(1).choice(len(g.y), 150, replace=False):
        me, now = g.address_names[g.address[i]], g.node_time[i]
        seen = t[t.block <= now]
        got, gave = seen[seen.b == me], seen[seen.a == me]
        both = pd.concat([got, gave]).block
        balance = max(got.usdt.sum() - gave.usdt.sum(), 0)
        want = [len(got), len(gave), got.usdt.sum(), gave.usdt.sum(), got.usdt.max() if len(got) else 0, gave.usdt.max() if len(gave) else 0, got.a.nunique(), gave.b.nunique(),
                (both // DAY).nunique(), balance, balance / max(got.usdt.sum(), 1), (now - both.min()) / DAY, (now - both.max()) / DAY]
        np.testing.assert_allclose(g.x[i], want, rtol=1e-4, atol=0.02, err_msg=str(dict(zip(FEATURES, want))))
        known = frozen.get(me, np.inf) < now
        assert np.isfinite(g.frozen_days_ago[i]) == known and (not known or abs(g.frozen_days_ago[i] - (now - frozen[me]) / DAY) < 1e-3)


def test_networks_by_hand(made_up):
    g, t, _ = made_up
    links = pd.DataFrame(np.column_stack([g.edge_index.T, g.network[g.edge_index[0]]]), columns=["u", "v", "network"])
    assert (g.network[g.edge_index[0]] == g.network[g.edge_index[1]]).all()
    for k in np.random.default_rng(2).choice(len(g.label_time), 60, replace=False):
        rows = np.flatnonzero(g.network == k)
        assert rows[0] == k and (g.node_time[rows] == g.node_time[k]).all()
        names = g.address_names[g.address[rows]]
        me, seen = names[0], t[t.block <= g.node_time[k]]
        others = pd.concat([seen[seen.a == me].rename(columns={"b": "o"}), seen[seen.b == me].rename(columns={"a": "o"})]).groupby("o").block.max()
        assert set(names[1:]) <= set(others.index) and len(names) - 1 == min(len(others), AROUND)
        inside = seen[seen.a.isin(names) & seen.b.isin(names)].groupby(["a", "b"]).agg(n=("usdt", "size"), usdt=("usdt", "sum"), first=("block", "min"), last=("block", "max"))
        mine = links[links.network == k]
        got = {(g.address_names[g.address[u]], g.address_names[g.address[v]]): g.edge_attr[i] for i, u, v in zip(mine.index, mine.u, mine.v)}
        assert set(got) == set(inside.index)
        for pair, row in inside.iterrows():
            np.testing.assert_allclose(got[pair], [row.n, row.usdt, (g.node_time[k] - row["first"]) / DAY, (g.node_time[k] - row["last"]) / DAY], rtol=1e-4, atol=0.01)


def test_labels_and_matching(made_up):
    g, t, frozen = made_up
    k = len(g.label_time)
    y, names = g.y[:k], g.address_names[g.address[:k]]
    assert (g.y[k:] == -1).all() and set(y) == {0, 1} and len(set(names)) == k
    for i in np.flatnonzero(y == 1):
        before = t[((t.a == names[i]) | (t.b == names[i])) & (t.block < frozen[names[i]])]
        assert g.label_time[i] == frozen[names[i]] and g.node_time[i] == before.block.max()
    assert (g.removed_time >= 0).sum() == 1 and (g.removed_time[y == 0] == -1).all()
    number, received = g.x[:k, 0] + g.x[:k, 1], g.x[:k, 2]
    for i in np.flatnonzero(y == 0):
        c = g.case[i]
        assert names[i] not in frozen and g.label_time[i] == -1 and 0 <= g.node_time[c] - g.node_time[i] < WINDOW
        assert np.digitize(number[i], NUMBER) == np.digitize(number[c], NUMBER) and np.digitize(received[i], MONEY) == np.digitize(received[c], MONEY)
    assert np.bincount(g.case[y == 0]).max() == NORMAL


def test_groups_and_time(made_up):
    g, _, _ = made_up
    for block in np.unique(g.label_time[g.label_time >= 0]):
        assert len(set(g.group[g.label_time == block])) == 1
    y = g.y[: len(g.group)]
    assert (np.bincount(g.group)[g.group[y == 0]] == 1).all() and len(set(g.group[y == 1])) <= 10
    train, test, unknown = time_order(g)
    assert train.any() and test.any() and not (train & test).any() and not (unknown & (train | test)).any()
    assert not set(g.group[train | unknown]) & set(g.group[test])
    split = np.quantile(g.label_time[g.label_time >= 0], 0.7)
    assert (g.label_time[train] <= split).all() and (g.node_time[: len(train)][test] > split).all() and (g.label_time[unknown] > split).all()


def test_time_order_keeps_a_late_freeze_out_of_training():
    none = np.zeros(0)
    g = Freezes(none, none, none, np.array([1, 2, 3, 9, 10, 3]), none, none, none, none, np.array([4, 5, 20, 12, -1, -1]), none, none, np.arange(6), none, none, none)
    train, test, unknown = time_order(g, 0.5)
    assert train.tolist() == [True, True, False, False, False, True] and test.tolist() == [False, False, False, True, True, False] and unknown.tolist() == [False, False, True, False, False, False]


def test_rewiring_exchanges_only_like_for_like(made_up):
    from benchmark.diagnostics.edge_control import freezes_task, rewire_links

    g, _, _ = made_up
    t, k = freezes_task(g), len(g.label_time)
    new = rewire_links(t.links, True, t.stratum, np.random.default_rng(0))
    assert new.shape[1] > 0.95 * t.links.shape[1] and (new != t.links[:, : new.shape[1]]).any()
    for side in (0, 1):  # a labeled wallet keeps its number of links each way, and never gets another labeled one
        assert (np.bincount(new[side], minlength=len(g.y))[:k] <= np.bincount(t.links[side], minlength=len(g.y))[:k]).all()
    assert not ((new < k).all(axis=0)).any() and (abs(g.node_time[new[0]] - g.node_time[new[1]]) < 30 * DAY).all()
    assert (t.y[:k] >= 0).all() and (t.y[k:] == -1).all() and not t.in_time[0][1][k:].any()
