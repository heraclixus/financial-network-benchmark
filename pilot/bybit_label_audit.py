"""What the BybitML labels measure, and why they cannot carry a money-flow task. (DESIGN.md 7.2)

usage: python pilot/bybit_label_audit.py <folder with the Ethereum each_day parquet files> <Tx_info_Bitcoin.csv>
needs pandas, pyarrow, scikit-learn
"""
import glob
import sys

import pandas as pd
from sklearn.metrics import roc_auc_score

GENUINE = {
    "ETH",
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",  # WETH
    "0xdac17f958d2ee523a2206206994597c13d831ec7",  # USDT
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",  # USDC
    "0x6b175474e89094c44da98b954eedeac495271d0f",  # DAI
    "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599",  # WBTC
}


def first_seen(d):
    ends = [d[["s", "t"]].set_axis(["a", "t"], axis=1), d[["r", "t"]].set_axis(["a", "t"], axis=1)]
    return pd.concat(ends).groupby("a")["t"].min()


def newcomers(d, tagged):
    """One row per address whose first appearance is receiving from a tagged address."""
    x = d[d["s"].isin(tagged) & (d["s"] != d["r"])]
    return x[x["t"] == x["r"].map(first_seen(d))].sort_values("amount", ascending=False).drop_duplicates("r")


def ethereum(folder):
    e = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(folder + "/*.parquet"))], ignore_index=True)
    e = e.rename(columns={"from": "s", "to": "r"}).assign(t=pd.to_numeric(e["timeStamp"]), amount=pd.to_numeric(e["value"]))
    label = e["tx_label"] > 0
    tagged = set(e.loc[e["from_label"] == 1, "s"]) | set(e.loc[e["to_label"] == 1, "r"])
    touches = e["s"].isin(tagged) | e["r"].isin(tagged)
    print(f"Ethereum: {len(e)} transfers, {label.sum()} labeled laundering, {len(tagged)} tagged addresses")
    print("  label equals 'touches a tagged address':", bool((touches == label).all()))

    lookalike = ~e["tokenSymbol"].map(lambda s: str(s).isascii())
    tp = (lookalike & label).sum()
    p, r = tp / lookalike.sum(), tp / label.sum()
    print(f"  labeled transfers of tokens spelled with non-ASCII letters: {tp} ({r:.1%})")
    print(f"  rule 'the token is spelled with non-ASCII letters': precision {p:.3f} recall {r:.3f} F1 {2 * p * r / (p + r):.3f}")

    paid = e[e["contractAddress"] == "ETH"].groupby("s")["r"].apply(set)
    pairs = e[lookalike & label].drop_duplicates(["s", "r"]).sample(3000, random_state=0)
    twin = [any(a != r and a[2:5] == r[2:5] and a[-3:] == r[-3:] for a in paid.get(s, ())) for s, r in zip(pairs["s"], pairs["r"])]
    print(f"  their receivers that imitate a real payee of the same sender (first 3 and last 3 characters): {sum(twin) / len(twin):.1%}")

    for name, d in (("all tokens", e), ("six genuine assets", e[e["contractAddress"].isin(GENUINE)])):
        n = newcomers(d, tagged)
        hit = n["r"].isin(tagged)
        print(f"  new addresses reached from a tagged one, {name}: {len(n)}, tagged {hit.mean():.1%}, not tagged {(~hit).sum()}")


def bitcoin(path):
    b = pd.read_csv(path).rename(columns={"fromaddress": "s", "toaddress": "r", "time": "t"})
    x = b[b["s"] != b["r"]]
    tagged = set(x.loc[x["label"] == 1, "s"]) | set(x.loc[x["label"] == 1, "r"])
    n = newcomers(b, tagged)
    n = n.assign(outputs=n["txhash"].map(x.groupby("txhash")["r"].nunique()))
    top = n.loc[n["label"] == 0, "s"].value_counts(normalize=True).head(2)
    spends = n["r"].isin(set(x["s"])).groupby(n["label"]).mean()
    print(f"Bitcoin: new addresses reached from a tagged one: {len(n)}, laundering {n['label'].mean():.1%}")
    print(f"  share of the others paid by just two wallets: {top.sum():.1%}")
    print(f"  AUROC of 'few receivers in the transaction' {roc_auc_score(n['label'], -n['outputs']):.3f}, of the amount {roc_auc_score(n['label'], n['amount']):.3f}")
    print(f"  seen spending later in the data: laundering {spends[1]:.1%}, others {spends[0]:.1%}")


if __name__ == "__main__":
    ethereum(sys.argv[1])
    bitcoin(sys.argv[2])
