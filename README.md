# financial-network-benchmark

A benchmark for financial risk on networks: fraud, default and illicit flows. In design; see [DESIGN.md](DESIGN.md).

Working so far:
- the FiGraph converter and task B1 (does a company without a fraud label get one next year?);
- label audits of the seven core graphs and FDCompCN, which left the core (DESIGN.md 6.1, 6.2 and 7.6): what their labels measure, how far one-line rules get,
  and what is left of a score when whole wallets, companies or the future are held out;
- a control that separates the number of links from who is linked, on the seven core graphs and FDCompCN (DESIGN.md 6.3);
- a test of that control on planted fraud, where the answer is known (DESIGN.md 6.4). On the wallet graph the usual signs
  of a gain were false too often, so a gain now has to exceed every false one seen on the same graph;
- wallets frozen by Tether as a new core graph, the only one with real label dates: audited, converted, with a card (DESIGN.md 7.6, `cards/usdt_freezes.md`);
- the Elliptic++ wallet features rebuilt as they stood at each time step, since the published ones cover the whole life.

```
uv sync
uv run python -m benchmark.datasets.figraph       # download 220 MB, verify, convert
uv run --group usdt python -m benchmark.datasets.usdt_transfers data/usdt/transfers 2022-01 2025-10   # 6 GB, about an hour
uv run --group usdt python -m benchmark.datasets.usdt_freezes <folder>   # 12 minutes, about 100 GB of memory
uv run --group usdt pytest
uv run python -m benchmark.temporal.run_spread    # writes results/spread.json, about half an hour
uv run python -m benchmark.temporal.power_spread  # positive control, about five minutes
uv run python -m benchmark.diagnostics.audit_bitcoin_m <file>    # download commands are in the modules
uv run python -m benchmark.diagnostics.audit_wallets <folder>
uv run python -m benchmark.diagnostics.audit_core <tfinance.npz> <fdcompcn.npz> <dgraphfin.npz>
uv run python -m benchmark.diagnostics.edge_control <graph> <file or folder>
uv run python -m benchmark.diagnostics.planted <graph> <file or folder>
uv run python -m benchmark.tables
```

Datasets are downloaded from their sources and never redistributed. Each has its own licence; see `cards/`.
