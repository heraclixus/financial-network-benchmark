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
    read = lambda name: json.loads(Path(f"results/audit_{name}.json").read_text())
    core = read("core")
    tables = [("Bitcoin-M", read("bitcoin_m")["splits"]), ("Elliptic++ wallets", read("wallets")["splits"])]
    tables += [(graph, core[graph]["splits"]) for graph in core]
    tables.insert(3, ("T-Finance, active accounts", core["T-Finance"]["splits_active_accounts_only"]))
    print("\nLabel audits, median (lowest to highest) over the draws\n")
    print("| Graph | Label | Split | Method | AUROC | AUPRC | F1 |")
    print("|---|---|---|---|---|---|---|")
    for graph, rows in tables:
        for r in rows:
            cells = [f"{r[k][0]:.3f}" + (f" ({r[k][1]:.3f} to {r[k][2]:.3f})" if r["runs"] > 1 else "") for k in ("auroc", "auprc", "f1")]
            print(f"| {graph} | {r.get('label', 'published')} | {r['split']} | {r['method']} | " + " | ".join(cells) + " |")


def edge_control() -> None:
    print("\nDoes it help to know who is linked? AUPRC, median of the draws; gain with lowest to highest draw\n")
    print("| Graph | Split | Measure | Features | + number of links | + neighbors' features | same, links rewired | Gain from who is linked | Between owners only |")
    print("|---|---|---|---|---|---|---|---|---|")
    for path in sorted(Path("results/edge_control").glob("*.json")):
        for task, t in json.loads(path.read_text()).items():
            for split, r in t["splits"].items():
                given, gains = r["inputs"], r["gains"]
                null = given.get("rewired in strata", given["rewired"])
                for m, name in (("auprc", "every node once"), ("auprc_by_owner", "every owner once")):
                    if m not in given["own"]:
                        continue
                    cell = lambda g: f"{g[m]['draws'][0]:+.3f} ({g[m]['draws'][1]:+.3f} to {g[m]['draws'][2]:+.3f}), {g[m]['draws_above_zero']}/{g[m]['of']}" if g else ""
                    print(f"| {path.stem}, {task} | {split} | {name} | " + " | ".join(f"{x[m][0]:.3f}" for x in (given["features"], given["own"], given["real"], null))
                          + f" | {cell(gains['who is linked'])} | {cell(gains.get('who is linked, between owners'))} |")


def planted() -> None:
    print("\nDoes the links test tell the truth? Fraud planted in real graphs, AUPRC gain from who is linked, median (lowest to highest) over the plants\n")
    print("| Graph | Planted | Judged on | Measure | Counted | Gain if the signal were read off exactly | Gain measured | Claimed |")
    print("|---|---|---|---|---|---|---|---|")
    ten = sorted(Path("results/planted").glob("*_ten_draws.json"))
    for path in sorted(set(Path("results/planted").glob("*.json")) - set(ten)):
        for setting, r in json.loads(path.read_text())["summary"].items():
            for kind, judged in (("gain", "the label"), ("gain on the true fraud", "the true fraud")):
                for measure, by in r.get(kind, {}).items():
                    for count, g in by.items():
                        cell = lambda v: f"{v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})"
                        print(f"| {path.stem} | {setting} | {judged} | {measure} | {count} | {cell(r['planted gain'][count])} | {cell(g['gain'])} | {g['claimed']} of {r['plants']} |")
    for path in ten:
        print(f"\n{path.stem}: how often each rule claims a gain\n")
        for setting, by in json.loads(path.read_text())["summary"].items():
            for measure, g in by.items():
                if measure != "plants":
                    print(f"- {setting}; {measure}: " + ", ".join(f"{k} {v} of {by['plants']}" for k, v in g.items() if k != "gain"))


if __name__ == "__main__":
    spread()
    power()
    audits()
    edge_control()
    planted()
