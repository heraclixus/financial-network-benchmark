"""Print the paper's tables from the files in results/.

    python -m benchmark.tables
"""
import json
from pathlib import Path


def spread() -> None:
    result = json.loads(Path("results/spread.json").read_text())
    names = {"own": "1 own features", "neighbours": "2 + linked companies' features", "events": "3 + their past events", "rewired": "4 as 3, rewired"}
    for years in ("2020-2021", "2019", "2022"):
        rows = [r for r in result["records"] if r["target_years"] == years]
        cases = sum({x["target_year"]: x["test_new_cases"] for x in result["runs"] if str(x["target_year"]) in years.split("-")}.values())
        print(f"\nB1, target years {years}, {cases} new cases\n")
        print("| Delay | Method | Input | AUROC | AUPRC | Precision top 1% | 3 minus 2, AUROC (95%) | p against rewired |")
        print("|---|---|---|---|---|---|---|---|")
        for r in rows:
            m = r["metrics"]
            gap = r.get("events_minus_neighbours_95")
            rewired = next((x for x in rows if (x["delay"], x["method"], x["input"]) == (r["delay"], r["method"], "rewired")), None)
            low_high, p = "", ""
            if gap:
                before = next(x for x in rows if (x["delay"], x["method"], x["input"]) == (r["delay"], r["method"], "neighbours"))
                low_high = f"{m['auroc'] - before['metrics']['auroc']:+.3f} ({gap['auroc'][0]:+.3f} to {gap['auroc'][1]:+.3f})"
            if rewired and r["input"] == "events":
                p = f"{rewired['p_events_not_better']['auroc']:.2f}"
            name = "floor: number of linked companies with a past event" if r["method"] == "count" else names[r["input"]]
            print(f"| {r['delay']} | {r['method']} | {name} | {m['auroc']:.3f} | {m['auprc']:.3f} | {m['precision_top1pct']:.3f} | {low_high} | {p} |")


def power() -> None:
    print("\nB1, how often the headline test finds a planted effect\n")
    print("| Linked through | Delay | Planted ratio | Found at p <= 0.05 | Mean AUROC gain |")
    print("|---|---|---|---|---|")
    for r in json.loads(Path("results/spread_power.json").read_text()):
        print(f"| {r['exposure']} | {r['delay']} | {r['planted_ratio']} | {r['found_at_p_0.05']:.0%} | {r['mean_auroc_gain']:+.3f} |")


def audits() -> None:
    print("\nLabel audits, median (lowest to highest) over the draws\n")
    print("| Graph | Label | Split | Method | AUROC | AUPRC | F1 |")
    print("|---|---|---|---|---|---|---|")
    for graph, name in (("Bitcoin-M", "bitcoin_m"), ("Elliptic++ wallets", "wallets")):
        for r in json.loads(Path(f"results/audit_{name}.json").read_text())["splits"]:
            cells = [f"{r[k][0]:.3f}" + (f" ({r[k][1]:.3f} to {r[k][2]:.3f})" if r["runs"] > 1 else "") for k in ("auroc", "auprc", "f1")]
            print(f"| {graph} | {r.get('label', 'published')} | {r['split']} | {r['method']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    spread()
    power()
    audits()
