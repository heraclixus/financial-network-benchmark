"""The wallet features of Elliptic++ as they stood at the end of each time step.

The published features cover an address's whole life and repeat the same values at every step. Here a state is an address
at the end of a step in which it is active, and its features use transactions up to that step only.

Same 55 columns. Counts, fees, blocks and counterparties are rebuilt from the transaction lists. The files do not say how
much each address paid or received, and it can be solved for in few early states. A gap would give away that the address
stays active later, so in every state a transaction's amount is divided equally among its listed payers, or receivers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from benchmark.datasets.elliptic import Elliptic

STATS = ("total", "min", "max", "mean", "median")
EQUAL_SHARE = ("btc_transacted", "btc_sent", "btc_received", "fees_as_share")  # columns that are not the published quantity


def blocks(g: Elliptic) -> np.ndarray:
    """Block of every transaction: that of an address seen in one block only, else the step's median within known bounds."""
    first, last = (g.x[:, g.names.index(k)].astype(np.int64) for k in ("first_block_appeared_in", "last_block_appeared_in"))
    low, high = np.zeros(len(g.tx_y), np.int64), np.full(len(g.tx_y), np.iinfo(np.int64).max)
    for who, which in (g.pays, g.gets):
        np.maximum.at(low, which, first[who])
        np.minimum.at(high, which, last[who])
    known = low == high
    middle = pd.Series(np.where(known, low, np.nan)).groupby(g.tx_step).transform("median").to_numpy()
    middle = np.where(np.isnan(middle), low, middle)
    return np.where(low > high, middle, np.clip(middle, low, high)).astype(np.int64)  # low > high: its addresses disagree


def events(g: Elliptic, block: np.ndarray) -> pd.DataFrame:
    """One row per address and transaction. An address on both sides gets its change back and counts as a payer."""
    side = lambda who, which, total: pd.DataFrame({"a": who, "t": which, "btc": (total / np.maximum(np.bincount(which, minlength=len(total)), 1))[which]})
    paid, got = side(*g.pays, g.tx_money["paid"]), side(*g.gets, g.tx_money["received"])
    e = pd.concat([paid.assign(pays=True), got.assign(pays=False)]).drop_duplicates(["a", "t"])
    e["step"], e["block"], e["fee"] = g.tx_step[e.t], block[e.t], g.tx_money["fee"][e.t]
    e["fee_share"] = e.fee * e.btc / np.where(e.pays, g.tx_money["paid"][e.t], g.tx_money["received"][e.t])
    return e.sort_values(["a", "block", "t"], ignore_index=True)


def features(e: pd.DataFrame, met: pd.DataFrame) -> pd.DataFrame:
    """Features of every address in `e` from its transactions `e` and its meetings `met` (me, other), one row per meeting."""
    ids = np.unique(e.a)
    out = pd.DataFrame(index=ids)

    def stats(name: str, who: pd.Series, value: pd.Series) -> None:
        s = value.groupby(who.to_numpy()).agg(["sum", "min", "max", "mean", "median"]).reindex(ids).fillna(0)
        for column, stat in zip(STATS, s):
            out[f"{name}_{column}"] = s[stat]

    sent, got = e[e.pays], e[~e.pays]
    count = lambda q: q.groupby("a").size().reindex(ids).fillna(0)
    first = lambda q: q.groupby("a").block.min().reindex(ids).fillna(0)
    out["num_txs_as_sender"], out["num_txs_as receiver"], out["total_txs"] = count(sent), count(got), count(e)
    out["first_block_appeared_in"], out["last_block_appeared_in"] = first(e), e.groupby("a").block.max()
    out["lifetime_in_blocks"] = out.last_block_appeared_in - out.first_block_appeared_in
    out["first_sent_block"], out["first_received_block"] = first(sent), first(got)
    out["num_timesteps_appeared_in"] = e.groupby("a").step.nunique()
    for name, q, value in (("btc_transacted", e, "btc"), ("btc_sent", sent, "btc"), ("btc_received", got, "btc"), ("fees", e, "fee"), ("fees_as_share", e, "fee_share")):
        stats(name, q.a, q[value])
    for name, q in (("blocks_btwn_txs", e), ("blocks_btwn_input_txs", sent), ("blocks_btwn_output_txs", got)):
        gap = q.groupby("a").block.diff()
        stats(name, q.a[gap.notna()], gap[gap.notna()])
    times = met.groupby(["me", "other"]).size().reset_index(name="times")
    out["num_addr_transacted_multiple"] = (times.times > 1).groupby(times.me).sum().reindex(ids).fillna(0)
    stats("transacted_w_address", times.me, times.times)
    return out


def meetings(g: Elliptic) -> pd.DataFrame:
    p = g.payments()
    m = pd.DataFrame({"me": np.r_[p.a, p.b], "other": np.r_[p.b, p.a]})
    return m.assign(step=g.tx_step[np.r_[p.t, p.t]])


def states(g: Elliptic) -> tuple[pd.DataFrame, np.ndarray]:
    """Address and step of every state, in order of step and address, and its features in the order of `g.names`."""
    e, met = events(g, blocks(g)), meetings(g)
    keys, x = [], []
    for step in np.unique(e.step):
        active = np.unique(e.a[e.step == step])
        past, seen = e[(e.step <= step) & e.a.isin(active)], met[(met.step <= step) & met.me.isin(active)]
        keys.append(pd.DataFrame({"a": active, "step": step}))
        x.append(features(past, seen)[g.names].to_numpy(np.float32))
    return pd.concat(keys, ignore_index=True), np.vstack(x)


def until(g: Elliptic, step: int) -> np.ndarray:
    """Features of every address at the end of one step, whether active in it or not; zeros if not seen yet."""
    e, met = events(g, blocks(g)), meetings(g)
    f = features(e[e.step <= step], met[met.step <= step])[g.names]
    return f.reindex(np.arange(len(g.payer))).fillna(0).to_numpy(np.float32)


def whole_life(g: Elliptic) -> np.ndarray:
    """The same recipe over all steps, to compare with the published features."""
    return until(g, int(g.tx_step.max()))
