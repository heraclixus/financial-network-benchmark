"""What the BybitML labels mean, and the base rate of the new-address task. (DESIGN.md 7.2)

usage: python pilot/bybit_new_addresses.py <folder with the each_day parquet files>   (needs pandas, pyarrow)
"""
import glob
import sys

import pandas as pd

e = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(sys.argv[1] + "/*.parquet"))], ignore_index=True)
e["t"] = pd.to_numeric(e["timeStamp"])
e["laundering"] = e["tx_label"] > 0  # 1: both sides tagged, 2: one side tagged
print("transfers", len(e), "addresses", len(set(e["from"]) | set(e["to"])), "laundering", int(e["laundering"].sum()))

tagged = set(e.loc[e["from_label"] == 1, "from"]) | set(e.loc[e["to_label"] == 1, "to"])
touches = e["from"].isin(tagged) | e["to"].isin(tagged)
print("tagged addresses", len(tagged), "| 'touches a tagged address' equals the label:", bool((touches == e["laundering"]).all()))

first = pd.concat([e[["from", "t"]].set_axis(["a", "t"], axis=1), e[["to", "t"]].set_axis(["a", "t"], axis=1)]).groupby("a")["t"].min()
x = e[e["from"].isin(tagged) & (e["from"] != e["to"])]
new = x[x["t"] == x["to"].map(first)].drop_duplicates("to")
hit = new["to"].isin(tagged)
print(f"new addresses reached by a tagged one {len(new)}, tagged themselves {hit.mean():.3f}, share of all tagged {hit.sum() / len(tagged):.2f}")

e = e.sort_values("t", kind="stable")
start = e["t"].min()
early = e[(e["t"] < start + 86400) & e["laundering"]]
taint, tp, fp, positives = set(early["from"]) | set(early["to"]), 0, 0, 0
for s, r, t, y in zip(e["from"], e["to"], e["t"], e["laundering"]):
    if t >= start + 86400:
        positives += y
        if s in taint:
            tp, fp = tp + y, fp + (not y)
            taint.add(r)
print(f"taint everything downstream of day 1: precision {tp / (tp + fp):.3f} recall {tp / positives:.3f}")
