"""Bitcoin-M (DIAM): addresses and payments of 13 days in 2015, labeled through WalletExplorer.

    curl -LO https://huggingface.co/datasets/Tommy-DING/crypto-illicit-account-detection-multigraphs/resolve/2b78597327f14cc21cb43d4934a6023045a5cfa4/BitcoinM_graph_dict.npz

The columns of edge_attr are, in the file, number of inputs, number of outputs, input amount, output amount, time.
The readme lists the amounts first.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmark.diagnostics.entities import joined, rebuild_transactions, verify

SHA256 = "c8400675d350e149e3504896f5b19b54e050569042ada45ba4b925a0a595caf4"


@dataclass
class BitcoinM:
    x: np.ndarray
    y: np.ndarray  # 1 gambling or mixing service, 0 other named service, -1 unknown
    edges: np.ndarray  # (2, rows) payer, receiver: every input of a transaction with every output
    time: np.ndarray
    tx: np.ndarray  # transaction of each row, rebuilt
    wallet: np.ndarray  # addresses that pay together


def load(path: str | Path) -> BitcoinM:
    z = np.load(verify(Path(path), SHA256), allow_pickle=False)
    edges, attr = z["edge_index"], z["edge_attr"]
    tx = rebuild_transactions(edges, attr[:, [0, 1, 4]], attr[:, 2], attr[:, 3])
    return BitcoinM(x=z["X"].astype(np.float32), y=z["y"].astype(np.int64), edges=edges, time=attr[:, 4], tx=tx, wallet=joined(edges[0], tx, len(z["y"])))
