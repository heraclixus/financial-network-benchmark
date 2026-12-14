"""Ethereum wallets frozen by Tether, normal wallets of similar size, and whoever they deal with. (DESIGN.md 4.1 and 7.6)

    python -m benchmark.datasets.usdt_transfers data/usdt/transfers 2022-01 2025-10      once, 6 GB, about an hour
    python -m benchmark.datasets.usdt_freezes <folder of the freeze events>              writes data/usdt/usdt_freezes.npz

Freeze events: data/eth_blacklist_events.csv of https://github.com/BitOKorg/tether-blacklist-research, commit feb98a4, CC BY 4.0.

Needs duckdb (uv sync --group usdt) and about 100 GB of memory. Addresses only, no names.

**Every labeled wallet has its own small network.** It is seen at one moment, its last transfer before its freeze, and so is everything
around it: the wallets it has dealt with (the 200 most recent), their features, and the transfers among them. A wallet that
turns up around several labeled ones has one row in each network, with the same `address`. Nothing after the moment is in the
file, except the label and the block of the freeze.

A normal wallet was never frozen, had its last transfer in the 30 days up to the moment of a frozen one, and has the same
number of transfers and amount received, in classes. Ten for each frozen wallet where there are ten; no wallet is used twice.
Transfers below 1 USDT are left out, because spam transfers link strangers.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from benchmark.datasets.figraph import _sha256

ROOT = Path("data/usdt")
EVENTS = {"eth_blacklist_events.csv": "4428d6e56c1b1cfdfe8290551c3f0987f735c9a59169e8d5b3738c1a6ea6f20e"}
TRANSFERS = 209_498_535  # of 1 USDT or more, January 2022 to October 2025
DAY = 7200  # blocks
WINDOW, ONE = 30 * DAY, 10**6
NORMAL, AROUND, SMALL = 10, 200, 100
NUMBER, MONEY = (2, 3, 6, 11, 31, 101, 1001), (1e2, 1e3, 1e4, 1e5, 1e6)  # classes for similar size
FEATURES = ("transfers in", "transfers out", "received", "sent", "largest in", "largest out", "payers", "payees", "active days",
            "balance", "share still held", "days since first transfer", "days since last transfer")
LINK_FEATURES = ("transfers", "amount", "days since first", "days since last")


@dataclass
class Freezes:
    x: np.ndarray  # (rows, 13) float32, amounts in USDT
    feature_names: np.ndarray
    y: np.ndarray  # 1 frozen, 0 normal, -1 a wallet around a labeled one
    node_time: np.ndarray  # block at which the row is seen
    network: np.ndarray  # which labeled wallet the row belongs to; rows 0 to networks-1 are the labeled wallets themselves
    address: np.ndarray  # index into address_names
    address_names: np.ndarray
    frozen_days_ago: np.ndarray  # if the address had already been frozen at that moment, else NaN. Never for a labeled wallet
    label_time: np.ndarray  # (networks,) block of the freeze, -1 for normal wallets
    removed_time: np.ndarray  # (networks,) block at which the freeze was lifted, -1 if it was not
    case: np.ndarray  # (networks,) the frozen wallet a normal one was matched to
    group: np.ndarray  # (networks,) frozen wallets of one case, which must stay on one side of a split; a normal wallet is alone
    edge_index: np.ndarray  # (2, links) rows, from payer to payee
    edge_attr: np.ndarray  # (links, 4) float32, up to the moment
    edge_attr_names: np.ndarray


def time_order(g: Freezes, share: float = 0.7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train, test and not-yet-known masks over the labeled wallets. The split is the block by which `share` of the freezes had happened.

    Train: seen before the split, and the freeze, if any, had happened. Test: seen after it, and no wallet of the group seen before.
    Not yet known: seen before the split and frozen after it. On the day of the split these look normal.
    """
    split = np.quantile(g.label_time[g.label_time >= 0], share)
    seen = g.node_time[: len(g.label_time)]
    early = np.zeros(g.group.max() + 1, bool)
    early[g.group[seen <= split]] = True
    return (seen <= split) & (g.label_time <= split), (seen > split) & ~early[g.group], (seen <= split) & (g.label_time > split)


def choose(pid: np.ndarray, pblock: np.ndarray, pmoney: np.ndarray, wallets: int, end: np.ndarray, number: np.ndarray, received: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Normal wallets for every frozen one. The pool's transfers are sorted by block; `end`, `number`, `received` describe the frozen wallets."""
    count, money, old, last = np.zeros(wallets), np.zeros(wallets), np.zeros(wallets), np.zeros(wallets, np.int64)
    free, out, at_end, at_start = np.ones(wallets, bool), [], 0, 0
    for i in np.argsort(end, kind="stable"):
        to, start = np.searchsorted(pblock, [end[i], end[i] - WINDOW], side="right")
        new = slice(at_end, to)
        count += np.bincount(pid[new], minlength=wallets)
        money += np.bincount(pid[new], pmoney[new], wallets)
        last[pid[new]] = pblock[new]  # sorted, so the latest one stays
        old += np.bincount(pid[at_start:start], minlength=wallets)
        at_end, at_start = to, start
        alike = np.flatnonzero(free & (count > old) & (np.digitize(count, NUMBER) == np.digitize(number[i], NUMBER)) & (np.digitize(money, MONEY) == np.digitize(received[i], MONEY)))
        taken = rng.choice(alike, min(NORMAL, len(alike)), replace=False)
        free[taken] = False
        out.append(pd.DataFrame({"case": i, "pool": taken, "moment": last[taken]}))
    return pd.concat(out, ignore_index=True)


def joined(n: int, pairs: np.ndarray) -> np.ndarray:
    return connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)[1]


def convert(transfers: str, events: str, out: Path, threads: int = 12, memory: str = "100GB", pool: str = "substr(hex, 20, 1) = '7'", small: int = SMALL, checked: bool = True) -> Path:
    import duckdb

    out.parent.mkdir(parents=True, exist_ok=True)
    if checked:
        for name, expected in EVENTS.items():
            if _sha256(Path(events)) != expected:
                raise ValueError(f"{events} is not the {name} this benchmark uses")
    db = duckdb.connect(config={"temp_directory": str(out.parent / "spill")})
    do, q = db.execute, lambda s: db.execute(s).df()
    do(f"SET threads={threads}; SET memory_limit='{memory}'; SET preserve_insertion_order=false")
    say = lambda s: print(s, file=sys.stderr, flush=True)

    # addresses as numbers, in alphabetical order; every transfer once from each side
    do(f"CREATE TABLE raw AS SELECT block, a, b, amount FROM read_parquet('{transfers}/*.parquet') WHERE amount >= {ONE} AND a <> b")
    n = do("SELECT count(*) FROM raw").fetchall()[0][0]
    if checked and n != TRANSFERS:
        raise ValueError(f"{n} transfers instead of {TRANSFERS}; run benchmark.datasets.usdt_transfers again")
    do("CREATE TABLE who AS SELECT hex, CAST(row_number() OVER (ORDER BY hex) - 1 AS INTEGER) id FROM (SELECT a hex FROM raw UNION SELECT b FROM raw)")
    do("CREATE TABLE t AS SELECT CAST(block AS INTEGER) block, p.id a, r.id b, amount / 1e6 usdt FROM raw JOIN who p ON p.hex = raw.a JOIN who r ON r.hex = raw.b")
    do("DROP TABLE raw")
    do("CREATE VIEW side AS SELECT a id, b other, block, usdt, false pays_in FROM t UNION ALL SELECT b, a, block, usdt, true FROM t")
    say(f"{n} transfers")

    # frozen wallets and their moment
    do(f"CREATE TABLE ev AS SELECT event, lower(substr(address, 3)) hex, CAST(blockNumber AS BIGINT) block FROM read_csv('{events}', all_varchar=true)")
    do("CREATE TABLE ever AS SELECT hex, min(block) frozen FROM ev WHERE event = 'AddedBlackList' GROUP BY 1")
    do("CREATE TABLE lifted AS SELECT hex, min(ev.block) removed FROM ev JOIN ever USING (hex) WHERE event = 'RemovedBlackList' AND ev.block > frozen GROUP BY 1")
    f = q("""SELECT who.id, frozen, coalesce(removed, -1) removed, max(block) moment, count(*) n, coalesce(sum(usdt) FILTER (pays_in), 0) received
             FROM ever JOIN who USING (hex) LEFT JOIN lifted USING (hex) JOIN side ON side.id = who.id AND block < frozen
             WHERE frozen <= (SELECT max(block) FROM t) GROUP BY ALL ORDER BY frozen, who.id""")

    # normal wallets, from a fixed sixteenth of all addresses
    p = do(f"""SELECT side.id, block, CASE WHEN pays_in THEN usdt ELSE 0 END money FROM side JOIN who ON who.id = side.id
               WHERE {pool} AND hex NOT IN (SELECT hex FROM ever) ORDER BY block, side.id, money""").fetchnumpy()
    ids, pid = np.unique(p["id"], return_inverse=True)
    normal = choose(pid, p["block"], p["money"], len(ids), f.moment.to_numpy(), f.n.to_numpy(), f.received.to_numpy(), np.random.default_rng(0))
    del p, pid
    labeled = pd.concat([
        pd.DataFrame({"id": f.id, "moment": f.moment, "y": 1, "label_time": f.frozen, "removed_time": f.removed, "case": np.arange(len(f))}),
        pd.DataFrame({"id": ids[normal.pool], "moment": normal.moment, "y": 0, "label_time": -1, "removed_time": -1, "case": normal.case}),
    ], ignore_index=True)
    labeled["network"] = np.arange(len(labeled))
    db.register("labeled_", labeled)
    do("CREATE TABLE labeled AS SELECT CAST(network AS INTEGER) network, CAST(id AS INTEGER) id, CAST(moment AS INTEGER) moment FROM labeled_")
    say(f"{len(f)} frozen wallets, {len(normal)} normal ones")

    # everybody they dealt with up to then; the most recent ones are kept
    do("CREATE TABLE dealt AS SELECT network, other id, moment, max(block) latest FROM side JOIN labeled USING (id) WHERE block <= moment GROUP BY ALL")
    do(f"""CREATE TABLE nodes AS SELECT CAST(row_number() OVER (ORDER BY around, network, id) - 1 AS INTEGER) node, network, id, moment FROM
           (SELECT network, id, moment, false around FROM labeled UNION ALL
            SELECT network, id, moment, true FROM dealt QUALIFY row_number() OVER (PARTITION BY network ORDER BY latest DESC, id) <= {AROUND})""")
    do("CREATE TABLE ids AS SELECT DISTINCT id FROM nodes")
    say(f"{do('SELECT count(*) FROM nodes').fetchall()[0][0]} rows, {do('SELECT count(*) FROM ids').fetchall()[0][0]} addresses")

    # running totals of every address, then the totals at the moment
    do("CREATE TABLE mine AS SELECT side.* FROM side JOIN ids USING (id)")
    do("""CREATE TABLE step AS SELECT id, block, sum(n_in) n_in, sum(n_out) n_out, sum(got) got, sum(gave) gave, max(big_in) big_in, max(big_out) big_out,
              sum(payer) payer, sum(payee) payee, sum(active) active FROM (
            SELECT id, block, count(*) FILTER (pays_in) n_in, count(*) FILTER (NOT pays_in) n_out, coalesce(sum(usdt) FILTER (pays_in), 0) got,
                   coalesce(sum(usdt) FILTER (NOT pays_in), 0) gave, coalesce(max(usdt) FILTER (pays_in), 0) big_in, coalesce(max(usdt) FILTER (NOT pays_in), 0) big_out,
                   0 payer, 0 payee, 0 active FROM mine GROUP BY id, block
            UNION ALL SELECT id, block, 0, 0, 0, 0, 0, 0, count(*) FILTER (pays_in), count(*) FILTER (NOT pays_in), 0
                   FROM (SELECT id, other, pays_in, min(block) block FROM mine GROUP BY ALL) GROUP BY id, block
            UNION ALL SELECT id, min(block), 0, 0, 0, 0, 0, 0, 0, 0, 1 FROM mine GROUP BY id, block // 7200) GROUP BY id, block""".replace("7200", str(DAY)))
    total = ", ".join(f"{'max' if c.startswith('big') else 'sum'}({c}) OVER w {c}" for c in ("n_in", "n_out", "got", "gave", "big_in", "big_out", "payer", "payee", "active"))
    do(f"CREATE TABLE run AS SELECT id, block, min(block) OVER w born, {total} FROM step WINDOW w AS (PARTITION BY id ORDER BY block ROWS UNBOUNDED PRECEDING)")
    do("DROP TABLE step")
    r = q("""SELECT node, network, nodes.id, moment, born, block latest, n_in, n_out, got, gave, big_in, big_out, payer, payee, active, hex, frozen
             FROM nodes ASOF JOIN run ON nodes.id = run.id AND nodes.moment >= run.block JOIN who ON who.id = nodes.id LEFT JOIN ever USING (hex) ORDER BY node""")
    balance = (r.got - r.gave).clip(lower=0)  # money from before 2022 is not seen
    x = np.column_stack([r.n_in, r.n_out, r.got, r.gave, r.big_in, r.big_out, r.payer, r.payee, r.active, balance, balance / r.got.clip(lower=1),
                         (r.moment - r.born) / DAY, (r.moment - r.latest) / DAY]).astype(np.float32)
    say("features done")

    # transfers inside each network up to its moment
    do("CREATE TABLE inside AS SELECT a, b, block, usdt FROM t WHERE a IN (SELECT id FROM ids) AND b IN (SELECT id FROM ids)")
    do("""CREATE TABLE pair AS SELECT a, b, block, min(block) OVER w born, sum(n) OVER w n, sum(usdt) OVER w usdt FROM
          (SELECT a, b, block, count(*) n, sum(usdt) usdt FROM inside GROUP BY ALL) WINDOW w AS (PARTITION BY a, b ORDER BY block ROWS UNBOUNDED PRECEDING)""")
    do("""CREATE TABLE meet AS SELECT p.node u, r.node v, p.id a, r.id b, p.moment FROM nodes p JOIN nodes r ON p.network = r.network AND p.id <> r.id
          SEMI JOIN (SELECT DISTINCT a, b FROM inside) k ON k.a = p.id AND k.b = r.id""")
    e = q("SELECT u, v, n, usdt, moment - born since_first, moment - block since_last FROM meet ASOF JOIN pair ON meet.a = pair.a AND meet.b = pair.b AND meet.moment >= pair.block ORDER BY u, v")
    say(f"{len(e)} links")

    # frozen wallets that belong together: frozen in one block, a direct transfer, or a shared counterparty with few counterparties.
    # Normal ones stay alone. Joining them as well makes chains that tie a quarter of all wallets, years apart, into one group.
    do(f"CREATE TABLE case_ AS SELECT * FROM dealt WHERE network < {len(f)}")
    direct = q(f"SELECT d.network u, l.network v FROM case_ d JOIN labeled l USING (id) WHERE l.network < {len(f)}").to_numpy()
    shared = q(f"""SELECT min(network) OVER (PARTITION BY id) u, network v FROM case_
                   WHERE id IN (SELECT id FROM side WHERE id IN (SELECT id FROM case_) GROUP BY id HAVING count(DISTINCT other) <= {small})""").to_numpy()
    batch = labeled[labeled.y == 1].groupby("label_time").network.transform("min")
    group = joined(len(labeled), np.vstack([direct, shared, np.column_stack([batch, batch.index])]))

    names, address = np.unique(r.hex.to_numpy(dtype=str), return_inverse=True)
    y, ago = np.full(len(r), -1, np.int8), ((r.moment - r.frozen) / DAY).to_numpy(np.float32)
    y[: len(labeled)] = labeled.y
    np.savez_compressed(
        out, x=x, feature_names=np.array(FEATURES), y=y, node_time=r.moment.to_numpy(np.int64), network=r.network.to_numpy(np.int32), address=address.astype(np.int32),
        address_names=names, frozen_days_ago=np.where(ago > 0, ago, np.nan).astype(np.float32), label_time=labeled.label_time.to_numpy(np.int64),
        removed_time=labeled.removed_time.to_numpy(np.int64), case=labeled.case.to_numpy(np.int32), group=group.astype(np.int32),
        edge_index=e[["u", "v"]].to_numpy(np.int32).T, edge_attr=np.column_stack([e.n, e.usdt, e.since_first / DAY, e.since_last / DAY]).astype(np.float32),
        edge_attr_names=np.array(LINK_FEATURES),
    )
    return out


def load(path: Path = ROOT / "usdt_freezes.npz") -> Freezes:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} is missing; see benchmark/datasets/usdt_freezes.py")
    with np.load(path) as z:
        return Freezes(**{k: z[k] for k in z.files})


if __name__ == "__main__":
    print(convert(str(ROOT / "transfers"), str(Path(sys.argv[1]) / "eth_blacklist_events.csv"), ROOT / "usdt_freezes.npz"))
