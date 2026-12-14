"""Elliptic and Elliptic++: Bitcoin transactions and the addresses that take part in them.

    uvx gdown --folder https://drive.google.com/drive/folders/1MRPXz79Lu_JGLlJ21MDfML44dKN9R08l

Elliptic labels a transaction by the party that controls its input addresses. Two wallet labels follow:
- source: the one in wallets_classes.csv; illicit if the address is on either side of an illicit transaction;
- payer: illicit (licit) if the address pays in an illicit (licit) transaction, unknown if it never pays in either.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.diagnostics.entities import joined, verify

SHA256 = {
    "wallets_classes.csv": "4e5132c99f941666bf1fefd4100a1428d339c9252ec6987909e1adf8eac902f9",
    "wallets_features.csv": "317daca2810c355ddfdb8c0dab34cf11d1aa90567fe975090c7e5a901386eb77",
    "AddrTx_edgelist.csv": "f5f903f752387f66a1bccaeff54e293b2e8470fcddf5eb56b88aa06fd23a8f3b",
    "TxAddr_edgelist.csv": "9f5afbdde7bc3d91fb7a4655be55799d6504cd0063ae55a0753a5a41189932b8",
    "txs_classes.csv": "013a11742969071a906878ded0319571df0657f9b7133e5c6cdb36217bf0d240",
    "txs_features.csv": "2db326ec8ddb68f1d810c1834e1ff62e0a8300378f0984a1e3b2ca82a439821b",
    "txs_edgelist.csv": "a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e",
}
LAST_TRAIN_STEP = 34
NEVER = 99
LABEL = {1: 1, 2: 0, 3: -1}


@dataclass
class Elliptic:
    tx_y: np.ndarray  # 1 illicit, 0 licit, -1 unknown
    tx_step: np.ndarray  # 1 to 49
    tx_x: np.ndarray  # the 93 local, then the 72 aggregate features; the aggregates are statistics of linked transactions
    tx_links: np.ndarray  # (2, E) a transaction whose output the other one spends
    tx_entity: np.ndarray  # the party that pays, -1 if no input address is listed
    tx_money: dict[str, np.ndarray]  # bitcoin paid, received and left as fee
    source: np.ndarray  # wallet labels, by address
    payer: np.ndarray
    entity: np.ndarray  # addresses that pay together
    x: np.ndarray  # the published wallet features, over the address's whole life
    names: list[str]
    pays: tuple[np.ndarray, np.ndarray]  # address, transaction: one row per input
    gets: tuple[np.ndarray, np.ndarray]  # address, transaction: one row per output

    def payments(self) -> pd.DataFrame:
        """Payer a, receiver b, transaction t; payments to oneself left out."""
        p = pd.DataFrame({"a": self.pays[0], "t": self.pays[1]}).merge(pd.DataFrame({"b": self.gets[0], "t": self.gets[1]}), on="t")
        return p[p.a != p.b]

    def first_step(self) -> np.ndarray:
        """Time step in which an address is first seen."""
        out = np.full(len(self.source), NEVER)
        for who, which in (self.pays, self.gets):
            np.minimum.at(out, who, self.tx_step[which])
        return out

    def label_step(self, label: str) -> np.ndarray:
        """Time step of the first transaction that gives an address its label."""
        y = getattr(self, label)
        out = np.full(len(y), NEVER)
        for who, which in (self.pays, self.gets) if label == "source" else (self.pays,):
            s = (y[who] >= 0) & (self.tx_y[which] == y[who])
            np.minimum.at(out, who[s], self.tx_step[which[s]])
        return out

    def time_order(self, label: str) -> tuple[np.ndarray, np.ndarray]:
        """Train: labeled by the last training step. Test: first seen after it."""
        y = getattr(self, label)
        return (y >= 0) & (self.label_step(label) <= LAST_TRAIN_STEP), (y >= 0) & (self.first_step() > LAST_TRAIN_STEP)


def load(folder: str | Path) -> Elliptic:
    files = {p.name: p for p in Path(folder).rglob("*.csv")}
    read = lambda name: pd.read_csv(verify(files[name], SHA256[name]))
    wallets, txs = read("wallets_classes.csv"), read("txs_classes.csv")
    node = pd.Series(np.arange(len(wallets)), index=wallets["address"])
    tx = pd.Series(np.arange(len(txs)), index=txs["txId"])
    tx_y = txs["class"].map(LABEL).to_numpy()
    features = read("txs_features.csv").set_index("txId").loc[txs["txId"]]
    paid, got, links = read("AddrTx_edgelist.csv"), read("TxAddr_edgelist.csv"), read("txs_edgelist.csv")
    a, ta = node[paid["input_address"]].to_numpy(), tx[paid["txId"]].to_numpy()
    entity = joined(a, ta, len(wallets))
    tx_entity = np.full(len(txs), -1)
    tx_entity[ta] = entity[a]
    pays_in = lambda v: np.bincount(a[tx_y[ta] == v], minlength=len(wallets)) > 0
    x = read("wallets_features.csv").drop_duplicates("address").set_index("address").drop(columns="Time step").loc[wallets["address"]]
    return Elliptic(
        tx_y=tx_y,
        tx_step=features["Time step"].to_numpy(),
        tx_x=features[[c for c in features if c.startswith(("Local_", "Aggregate_"))]].to_numpy(np.float32),
        tx_links=np.stack([tx[links.iloc[:, i]].to_numpy() for i in (0, 1)]),
        tx_entity=tx_entity,
        tx_money={k: features[c].to_numpy() for k, c in (("paid", "in_BTC_total"), ("received", "out_BTC_total"), ("fee", "fees"))},
        source=wallets["class"].map(LABEL).to_numpy(),
        payer=np.where(pays_in(1), 1, np.where(pays_in(0), 0, -1)),
        entity=entity,
        x=x.to_numpy(np.float32),
        names=list(x.columns),
        pays=(a, ta),
        gets=(node[got["output_address"]].to_numpy(), tx[got["txId"]].to_numpy()),
    )
