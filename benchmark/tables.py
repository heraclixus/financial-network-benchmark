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


def yardsticks() -> None:
    """Section 8: medians over the draws, and the three questions with the rule "better in at least 90% of the draws"."""
    rows = [json.loads(line) for path in sorted(Path("results/yardsticks").glob("*.jsonl")) for line in path.read_text().splitlines()]
    if not rows:
        return
    import numpy as np

    budget = lambda r: {"L0": "none", "L1": f"{100 * r['budget']:g}%", "L1+": f"{r['budget']:g} fraud", "L2": "60%"}[r["regime"]]
    for graph in dict.fromkeys(r["graph"] for r in rows):
        mine = [r for r in rows if r["graph"] == graph]
        m = "auprc_by_owner" if "auprc_by_owner" in mine[0] else "auprc"
        ref = next(r for r in mine if r["method"] == "isolation forest")
        print(f"\nYardsticks on {graph}: {m.upper().replace('_BY_OWNER', ', every owner once')}, median of {len(ref['draw'])} draws. "
              f"Test: {ref['test'][0]} nodes, {ref['test_fraud'][0]} fraud. Label-free reference: {np.median(ref[m]):.3f}\n")
        for source in [s for s in dict.fromkeys(r["source"] for r in mine) if s != "none"]:
            cells = [r for r in mine if r["source"] == source]
            budgets = list(dict.fromkeys(budget(r) for r in cells))
            print(f"Source {source}\n\n| Method | " + " | ".join(budgets) + " |\n|---|" + "---|" * len(budgets))
            for method in dict.fromkeys(r["method"] for r in cells):
                by = {budget(r): r for r in cells if r["method"] == method}
                print(f"| {method} | " + " | ".join(f"{np.median(by[b][m]):.3f}" if b in by else "" for b in budgets) + " |")
            fraud = {budget(r): int(np.median(r["revealed_fraud"])) for r in cells if r["method"] == "random forest"}
            print("| fraud labels revealed | " + " | ".join(str(fraud.get(b, "")) for b in budgets) + " |")
            below = {budget(r): sum(a < b for a, b in zip(r[m], ref[m])) for r in cells if r["method"] == "xgboost, graph"}
            print("| draws where xgboost, graph is below the reference | " + " | ".join(f"{below[b]} of {len(ref[m])}" for b in budgets) + " |\n")


if __name__ == "__main__":
    spread()
    power()
    audits()
    edge_control()
    planted()
    yardsticks()
    questions()


def questions() -> None:
    """Section 8, questions (a) to (c), with the rule fixed before the runs: better when it wins in at least 90% of the draws.
    Under (a) and (c) the two sides saw the same labels in each draw; under (b) they did not (R and T draw from different pools),
    so there a draw is paired with the draw of the same number."""
    rows = [json.loads(line) for path in sorted(Path("results/yardsticks").glob("*.jsonl")) for line in path.read_text().splitlines()]
    if not rows:
        return
    import math

    import numpy as np

    budget = lambda r: {"L1": f"{100 * r['budget']:g}%", "L1+": f"{r['budget']:g} fraud", "L2": "60%"}[r["regime"]]

    def call(a: list, b: list) -> str:
        """+ when a wins in at least 90% of the draws, - when b does, . otherwise."""
        need = math.ceil(0.9 * len(a))
        win, lose = sum(x > y for x, y in zip(a, b)), sum(y > x for x, y in zip(a, b))
        return "+" if win >= need else "-" if lose >= need else "."

    for graph in dict.fromkeys(r["graph"] for r in rows):
        mine = [r for r in rows if r["graph"] == graph]
        m = "auprc_by_owner" if "auprc_by_owner" in mine[0] else "auprc"
        ref = next(r for r in mine if r["method"] == "isolation forest")
        cell = {(r["source"], budget(r), r["method"]): r for r in mine if r["method"] != "isolation forest"}
        sources = [s for s in dict.fromkeys(r["source"] for r in mine) if s != "none"]
        methods = list(dict.fromkeys(r["method"] for r in mine if r["method"] != "isolation forest"))
        budgets = list(dict.fromkeys(budget(r) for r in mine if r["method"] != "isolation forest" and r["source"] != "N"))
        print(f"\n{graph}: {m}, {len(ref['draw'])} draws; label-free reference {np.median(ref[m]):.3f} (AUROC {np.median(ref['auroc']):.3f})\n")
        print("(a) methods better than the reference, of " + str(len(methods)) + "; xgboost, graph: share of its 60% gain over the reference\n")
        print("| Source | " + " | ".join(budgets) + " |\n|---|" + "---|" * len(budgets))
        for s in sources:
            out = []
            for b in budgets:
                if (s, b, "xgboost") not in cell:
                    out.append("")
                    continue
                n = sum(call(cell[(s, b, k)][m], ref[m]) == "+" for k in methods)
                top, low = np.median(cell[("R" if s == "N" else s, "60%", "xgboost, graph")][m]), np.median(ref[m])
                share = (np.median(cell[(s, b, "xgboost, graph")][m]) - low) / (top - low)
                out.append(f"{n}; {share:.0%}")
            print(f"| {s} | " + " | ".join(out) + " |")
        if len(sources) > 1 and "R" in sources:
            print("\n(b) R against the other sources, same method and budget: + R better. Methods in order: " + ", ".join(methods) + "\n")
            print("| Source | " + " | ".join(budgets) + " |\n|---|" + "---|" * len(budgets))
            for s in sources[1:]:
                print(f"| R vs {s} | " + " | ".join("".join(call(cell[("R", b, k)][m], cell[(s, b, k)][m]) for k in methods) if (s, b, methods[0]) in cell else "" for b in budgets) + " |")
            if "T" in sources and "T+d" in sources:
                print("| T vs T+d | " + " | ".join("".join(call(cell[("T", b, k)][m], cell[("T+d", b, k)][m]) for k in methods) for b in budgets) + " |")
            if "N" in sources and "T" in sources:
                print("| N vs T | " + "".join(call(cell[("N", "5%", k)][m], cell[("T", "5%", k)][m]) for k in methods) + " (5% only) |")
        print("\n(c) does the graph help: + with links or neighbors better than features alone, same learner, same labels\n")
        print("| Source | Comparison | " + " | ".join(budgets) + " |\n|---|---|" + "---|" * len(budgets))
        for s in sources:
            for learner in ("random forest", "xgboost"):
                for kind in ("links", "graph"):
                    out = [call(cell[(s, b, f"{learner}, {kind}")][m], cell[(s, b, learner)][m]) if (s, b, learner) in cell else "" for b in budgets]
                    print(f"| {s} | {learner}, {kind} | " + " | ".join(out) + " |")
            for name in [k for k, v in cell[(s, budgets[0] if s != "N" else "5%", "xgboost")].items() if isinstance(v, list) and v and isinstance(v[0], dict)]:
                mm = m if m in cell[(s, budgets[0] if s != "N" else "5%", "xgboost")][name][0] else "auprc"
                out = [call([d[mm] for d in cell[(s, b, "xgboost, graph")][name]], [d[mm] for d in cell[(s, b, "xgboost")][name]]) if (s, b, "xgboost") in cell else "" for b in budgets]
                print(f"| {s} | xgboost, graph; {name} | " + " | ".join(out) + " |")
