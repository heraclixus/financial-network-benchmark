# Frozen USDT wallets

| | |
|---|---|
| Source | Transfers: https://huggingface.co/datasets/BlockDB/ETH-and-ERC20-Transfers-Ethereum-Cryptocurrency-Data, revision `5106ab0`. Freezes: https://github.com/BitOKorg/tether-blacklist-research, commit `feb98a4`, Ethereum file |
| Licence | CC BY 4.0, both: name BlockDB and BitOK. Not redistributed here |
| Node | An Ethereum address as it stood at one block. 158,894 rows for 117,292 addresses |
| Network | Each labeled wallet has its own: the 200 wallets it dealt with most recently, all seen at the same block. The median network has 4 wallets, the largest 201 |
| Link | From payer to payee, all transfers of 1 USDT or more between two wallets of one network up to that block. 461,650 links |
| Features | 13 per wallet, computed here from 209 million transfers since January 2022: counts, amounts, counterparties, balance, age. 4 per link |
| Label | 1,092 frozen wallets and 10,576 normal ones |
| Checksum | source files and number of transfers in `benchmark/datasets/usdt_freezes.py` |

**Who labeled, on what evidence.** Tether, which can block an address in its contract. It gives no reasons. Outside accounts name requests by police,
sanctions lists and its own monitoring. No court order is needed, and at least one freeze is being fought in court. 47 of the freezes were lifted later
(`removed_time`).

**What normal means.** Never frozen, up to May 2026, and similar to a frozen wallet in number of transfers and amount received. Not known to be clean.
Freezes before May 2024 are not in the source, so a few normal wallets may have been frozen before that.

**Does the rule use the links?** Partly, through the case. 33.5% of frozen wallets have dealt with another frozen one, against 0.9% of similar wallets, and 73% of
linked pairs were frozen within a day (DESIGN.md 7.6). Hold out whole groups.

**Does one entity own many labels?** Yes: the 1,092 frozen wallets fall into 487 groups. `group` joins frozen wallets by freeze block, direct transfer, or a shared counterparty that has at most 100. The
largest group has 225 wallets.

**Does the label have a date?** Yes, the block of the freeze, the only real one in the benchmark. `time_order` uses it: a wallet seen before the split and frozen after
it is neither training nor test but "not yet known". On the day of the split it looks normal.

**Watch out**
- Tether freezes wallets that still hold money. Balance alone reaches 0.78 AUROC against the matched wallets. Against random ones the task would be easy.
- A frozen wallet is seen at its last transfer before the freeze, a normal one at its last transfer in the 30 days before that. Never
  measure anything up to the freeze itself: the wait would give the label away.
- A network reaches one step. Methods that look further see little more.
- Money received before 2022 is unknown, so a balance can be too low.
- If a wallet around a labeled one had been frozen by then, `frozen_days_ago` says so. That is knowledge a detector would have had.
- Ethereum only. Most freezes are on Tron.
- Addresses only, no names. Do not try to find out who owns them.
