# financial-network-benchmark

A benchmark for financial risk on networks: fraud, default and illicit flows. In design; see [DESIGN.md](DESIGN.md).

Working so far:
- the FiGraph converter and task B1 (does a company without a fraud label get one next year?);
- label audits of Elliptic, the Elliptic++ wallets and Bitcoin-M: what their labels measure, and what is left of a score
  when whole wallets or the future are held out.

```
uv sync
uv run python -m benchmark.datasets.figraph       # download 220 MB, verify, convert
uv run pytest
uv run python -m benchmark.temporal.run_spread    # writes results/spread.json, about half an hour
uv run python -m benchmark.temporal.power_spread  # positive control, about five minutes
uv run python -m benchmark.diagnostics.audit_bitcoin_m <file>    # download commands are in the two modules
uv run python -m benchmark.diagnostics.audit_wallets <folder>
uv run python -m benchmark.tables
```

Datasets are downloaded from their sources and never redistributed. Each has its own licence; see `cards/`.
