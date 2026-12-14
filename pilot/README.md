# Pilot measurements

Exploratory scripts behind the numbers marked *pilot* in `DESIGN.md`. They are kept so that those numbers can be
traced, and will be replaced by the benchmark's own code. They need data you download yourself; nothing is
redistributed here.

| Script | Behind | Data |
|---|---|---|
| `figraph_spread.py` | 7.1, "Is there a signal?" and the table of new cases | `data/<year>/` of https://github.com/XiaoguangWang23/FiGraph |
| `bybit_label_audit.py` | 7.2 | `Bybit-EC/each_day/*.parquet` and `Bybit-BC/Tx_info_Bitcoin.csv` of BybitML, linked from https://arxiv.org/abs/2608.17355 |
| `berka_network.py` | 7.4, Berka row | `trans.csv`, `loan.csv` of https://github.com/myloginid/Berka-Banking-Demo |
| `wallet_owner_check.py` | 6.3, the ten owners behind the two ways of counting | the Elliptic++ files of `benchmark/datasets/elliptic.py` |
| `usdt_extract.py` | 7.6, the transfers | reads https://huggingface.co/datasets/BlockDB/ETH-and-ERC20-Transfers-Ethereum-Cryptocurrency-Data over the network, writes 6 GB |
| `usdt_freeze_audit.py` | 7.6, all numbers | the files of `usdt_extract.py`, and the freeze events for Ethereum published by BitOK (bitok.org) |
