"""Audit of "frozen by Tether" as a label: is it made by the links? (DESIGN.md 7.6, questions 1 to 5)

    uv run --no-project --with duckdb --with pandas --with scikit-learn python pilot/usdt_freeze_audit.py <folder of benchmark/datasets/usdt_transfers.py> <freeze events .csv> [threads]

Freeze events: BitOK, CC BY 4.0, Ethereum, from May 2024. Freezes before that are not in the file, so some older frozen addresses
pass as normal. Holds wallet addresses only. Prints counts; writes nothing.
"""
import sys

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

DAY = 7200  # blocks
WINDOW, ONE, HUB, SMALL = 30 * DAY, 10**6, 1000, 100
CONTROLS, SAMPLE = 10, 20  # controls for each frozen address; one in SAMPLE addresses can be a control
NUMBER, MONEY = [2, 3, 6, 11, 31, 101, 1001], [1e2, 1e3, 1e4, 1e5, 1e6]


def auroc(a: np.ndarray, b: np.ndarray) -> float:
    r = rankdata(np.r_[a, b])
    return (r[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b))


def main(folder: str, events: str, threads: str = "16") -> None:
    db = duckdb.connect()
    db.execute(f"SET threads={int(threads)}; SET memory_limit='60GB'; SET preserve_insertion_order=false")
    q = lambda s: db.execute(s).df()
    rng = np.random.default_rng(0)
    db.execute(f"CREATE VIEW t AS SELECT block, a, b, amount FROM read_parquet('{folder}/*.parquet') WHERE amount >= {ONE} AND a <> b")
    low, high, n = db.execute("SELECT min(block), max(block), count(*) FROM t").fetchall()[0]
    db.execute(f"CREATE TABLE ev AS SELECT event, lower(substr(address, 3)) addr, blockNumber::BIGINT block FROM read_csv('{events}', all_varchar=true)")
    db.execute(f"CREATE TABLE ever AS SELECT DISTINCT addr FROM ev WHERE event = 'AddedBlackList'")
    db.execute(f"CREATE TABLE f AS SELECT addr, min(block) frozen FROM ev WHERE event = 'AddedBlackList' GROUP BY 1 HAVING min(block) <= {high}")
    print(f"{n} transfers of 1 USDT or more, blocks {low} to {high}; {len(q('SELECT * FROM f'))} addresses frozen up to then")
    print(q("SELECT event, count(DISTINCT ev.addr) addresses FROM ev JOIN f USING (addr) GROUP BY 1").to_string(index=False))

    # every transfer of a frozen address before its freeze, from its own side
    db.execute("""CREATE TABLE own AS SELECT f.addr, frozen, block, b other, amount, -1 way FROM t JOIN f ON t.a = f.addr WHERE block < frozen
                  UNION ALL SELECT f.addr, frozen, block, a, amount, 1 FROM t JOIN f ON t.b = f.addr WHERE block < frozen""")
    f = q("SELECT f.addr, f.frozen, max(block) last FROM f LEFT JOIN own USING (addr) GROUP BY ALL ORDER BY f.frozen, f.addr")
    print(f"with a transfer before the freeze: {f['last'].notna().sum()}; without: {f['last'].isna().sum()}")
    f = f.dropna().astype({"last": "int64"}).reset_index(drop=True)
    gap = (f.frozen - f["last"]) / DAY
    print("days from last transfer to freeze, quartiles and 90%:", np.quantile(gap, [0.25, 0.5, 0.75, 0.9]).round(1).tolist())
    batch = f.groupby("frozen").size()
    print(f"freeze blocks {len(batch)}; addresses frozen in a block with others {batch[batch > 1].sum()}; largest {batch.max()}")

    # controls: a sample of addresses, all their transfers, sorted by address
    db.execute(f"""CREATE TABLE pool AS SELECT addr, block, amount, way FROM
                   (SELECT a addr, block, amount, -1 way FROM t WHERE hash(a) % {SAMPLE} = 0 UNION ALL SELECT b, block, amount, 1 FROM t WHERE hash(b) % {SAMPLE} = 0)
                   WHERE addr NOT IN (SELECT addr FROM ever)""")
    names = q("SELECT DISTINCT addr FROM pool ORDER BY addr").addr.to_numpy()
    db.register("names", pd.DataFrame({"addr": names, "id": np.arange(len(names))}))
    p = db.execute("SELECT id, block, amount, way FROM pool JOIN names USING (addr) ORDER BY block").fetchnumpy()
    pid, pblock, pin = p["id"], p["block"], np.where(p["way"] > 0, p["amount"], 0) / ONE
    print(f"{len(names)} addresses can be controls, {len(pid)} of their transfers", flush=True)
    mine = q("SELECT addr, count(*) n, sum(CASE WHEN way > 0 THEN amount ELSE 0 END) / 1e6 received FROM own GROUP BY 1").set_index("addr").loc[f.addr]
    rows, missing, m = [], 0, len(names)
    count, old, money, at_end, at_start = np.zeros(m), np.zeros(m), np.zeros(m), 0, 0  # up to `end`, and up to 30 days before it
    for i in np.argsort(f["last"].to_numpy(), kind="stable"):
        end, number, received = f["last"][i], mine.n.iloc[i], mine.received.iloc[i]
        to, start = np.searchsorted(pblock, [end, end - WINDOW], side="right")
        count += np.bincount(pid[at_end:to], minlength=m)
        money += np.bincount(pid[at_end:to], pin[at_end:to], m)
        old += np.bincount(pid[at_start:start], minlength=m)
        at_end, at_start = to, start
        active = active_last = count > old
        alike = np.flatnonzero(active & (np.digitize(count, NUMBER) == np.digitize(number, NUMBER)) & (np.digitize(money, MONEY) == np.digitize(received, MONEY)))
        active = np.flatnonzero(active)
        missing += len(alike) < CONTROLS
        rows += [(i, "random", c) for c in rng.choice(active, CONTROLS, replace=False)]
        rows += [(i, "matched", c) for c in rng.choice(alike, min(CONTROLS, len(alike)), replace=False)]
    c = pd.DataFrame(rows, columns=["case", "kind", "id"])
    c["addr"], c["end"] = names[c.id], f["last"].to_numpy()[c.case]
    print(f"frozen addresses with fewer than {CONTROLS} matched controls: {missing}", flush=True)
    assert (count == np.bincount(pid[pblock <= end], minlength=m)).all() and (active_last == np.isin(np.arange(m), pid[(pblock <= end) & (pblock > end - WINDOW)])).all()
    del p, pid, pblock, pin

    # the transfers of everybody who is compared, up to the moment of comparison
    f["case"], f["kind"], f["end"] = np.arange(len(f)), "frozen", f["last"]
    who = pd.concat([f[["case", "kind", "addr", "end"]], c[["case", "kind", "addr", "end"]]], ignore_index=True)
    who["key"] = np.arange(len(who))
    db.register("who", who)
    db.execute("""CREATE TABLE seen AS SELECT key, block, b other, amount, -1 way FROM t JOIN who ON t.a = who.addr WHERE block <= who."end"
                  UNION ALL SELECT key, block, a, amount, 1 FROM t JOIN who ON t.b = who.addr WHERE block <= who."end" """)
    db.execute("""CREATE TABLE size AS SELECT addr, approx_count_distinct(peer) peers FROM
                  (SELECT a addr, b peer FROM t WHERE a IN (SELECT other FROM seen) UNION ALL SELECT b, a FROM t WHERE b IN (SELECT other FROM seen)) GROUP BY 1""")
    link = q("SELECT DISTINCT key, other, peers FROM seen JOIN size ON other = size.addr")
    when = dict(zip(*q("SELECT addr, frozen FROM f").to_numpy().T))
    ever = set(q("SELECT addr FROM ever").addr)
    link = link.merge(who[["key", "kind", "case"]], on="key")
    link["frozen"] = link.other.isin(ever)

    print("\n1. share with a direct transfer to or from a frozen address that is not a hub")
    hit = link[link.frozen & (link.peers <= HUB)].groupby("key").size()
    who["hit"] = who.key.isin(hit.index)
    for k, g in who.groupby("kind", sort=False):
        print(f"   {k:8s} {g.hit.sum():5d} of {len(g):5d}  {g.hit.mean():.2%}")

    near = link[(link.kind == "frozen") & (link.peers <= HUB)]
    pairs = {tuple(sorted((f.addr[r.case], r.other))) for r in near[near.other.isin(when)].itertuples()}
    d = np.array([abs(when[a] - when[b]) for a, b in pairs], dtype=float) / DAY
    every = f.frozen.to_numpy()
    a, b = rng.integers(0, len(every), (2, 200000))
    r = np.abs(every[a] - every[b])[a != b] / DAY
    print(f"\n2. days between the freezes of two addresses: {len(d)} linked pairs against random pairs")
    for name, v in (("linked", d), ("random", r)):
        print(f"   {name}: same block {np.mean(v == 0):.1%}, within a day {np.mean(v <= 1):.1%}, within 30 days {np.mean(v <= 30):.1%}, median {np.median(v):.0f} days")

    at = {a: i for i, a in enumerate(f.addr)}
    shared = near[near.peers <= SMALL].groupby("other").case.apply(list)
    ways = {"same block": [g.index.tolist() for _, g in f.groupby("frozen")], "direct transfer": [[at[a], at[b]] for a, b in pairs if a in at and b in at],
            "shared small counterparty": [g for g in shared if len(g) > 1]}
    print("\n3. groups")
    label = None
    for name, use in [(k, [k]) for k in ways] + [("all three", list(ways))]:
        e = np.array([(g[0], x) for k in use for g in ways[k] for x in g[1:]]).reshape(-1, 2)
        m, label = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(f), len(f))), directed=False)
        first = f.frozen.groupby(label).min()
        sizes = np.sort(np.bincount(label))[::-1]
        late = int((first > every.min() + 0.7 * (every.max() - every.min())).sum())
        print(f"   {name}: {m} groups, {late} first frozen in the last 30% of the period; alone {np.sum(sizes == 1)}; largest {sizes[:5].tolist()}")

    s = q("""SELECT key, count(*) n, count(DISTINCT other) counterparties, sum(CASE WHEN way > 0 THEN amount ELSE 0 END) / 1e6 received,
             sum(CASE WHEN way < 0 THEN amount ELSE 0 END) / 1e6 sent, min(block) first, max(block) latest FROM seen GROUP BY 1""").merge(who, on="key")
    s["balance"] = (s.received - s.sent).clip(lower=0)
    # age runs to the address's own last transfer. Up to the moment of comparison it would give the label away: that moment is the
    # last transfer of the frozen address, so a frozen address with one transfer would have age 0 and a control never.
    s["share still held"], s["age in days"] = s.balance / s.received.clip(lower=1), (s.latest - s["first"]) / DAY
    print("\n4. single quantities: medians, and AUROC against controls (0.5 is chance; below 0.5 means frozen ones have less)")
    for v in ("n", "counterparties", "received", "sent", "balance", "share still held", "age in days"):
        g = {k: x[v].to_numpy() for k, x in s.groupby("kind")}
        print(f"   {v:17s} frozen {np.median(g['frozen']):12.2f}  random {np.median(g['random']):10.2f}  AUROC random {auroc(g['frozen'], g['random']):.3f}  matched {auroc(g['frozen'], g['matched']):.3f}")

    group = dict(zip(f.addr, label))
    outside = near[[group.get(o, -1) != label[i] for o, i in zip(near.other, near.case)]]
    small_shared = {(i, o) for o, g in shared.items() if len(g) > 1 for i in g}
    left = outside[[(i, o) not in small_shared for o, i in zip(outside.other, outside.case)]]
    print(f"\n5. frozen addresses with a link that is not a hub: {near.case.nunique()} of {len(f)}; without links inside a group {outside.case.nunique()}; "
          f"and without the shared small counterparties {left.case.nunique()}")
    print(f"   only hubs: {len(f) - near.case.nunique()}")

    print("\nAfter seeing 1 to 5, so exploratory:")
    early = near[near.other.isin(when)].copy()
    early["lead"] = (f.frozen.to_numpy()[early.case] - early.other.map(when).astype(float)) / DAY
    print("   frozen addresses whose linked address was already frozen, by at least " +
          ", ".join(f"{k} day(s) {early[early.lead >= k].case.nunique()}" for k in (1, 7, 30)) + f", of {len(f)}")
    seven = ["n", "counterparties", "received", "sent", "balance", "share still held", "age in days"]
    s["group"], s["late"] = label[s.case], (f.frozen.groupby(label).min() > np.quantile(every, 0.7)).to_numpy()[label[s.case]]
    for against in ("random", "matched"):
        x = s[s.kind.isin(["frozen", against])]
        y, late = (x.kind == "frozen").to_numpy(), x.late.to_numpy()
        score = HistGradientBoostingClassifier(random_state=0).fit(x[seven][~late], y[~late]).predict_proba(x[seven][late])[:, 1]
        print(f"   the seven quantities together, boosted trees, groups first frozen in the last 30% of freezes as test, against {against} controls: "
              f"AUROC {roc_auc_score(y[late], score):.3f}, AUPRC {average_precision_score(y[late], score):.3f} at a share of {y[late].mean():.3f}, {y[late].sum()} frozen")
    for floor in (1e3, 1e4):
        x = s[s.kind.isin(["frozen", "random"]) & (s.balance >= floor)]
        print(f"   among addresses holding at least {floor:.0f} USDT: {(x.kind == 'frozen').sum()} frozen, {(x.kind == 'random').sum()} random controls")


if __name__ == "__main__":
    main(*sys.argv[1:])
