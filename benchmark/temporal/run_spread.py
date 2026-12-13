"""Run task B1 and write results/spread.json.

    python -m benchmark.temporal.run_spread

Fixed before any result was seen:
- headline: target years 2020 and 2021 together, delay of 2 years, AUROC;
- question: do past events at linked companies (input `events`) add to everything else (input `neighbours`)?
- two comparisons, both needed: against `neighbours`, and against `rewired` events;
- one configuration per method, no tuning. Target year 2022 is reported apart, 2019 only for delays 0 and 1.

`stacked` exists because 9 event columns among 1,500 financial ones can be missed by the other two. It puts the
out-of-fold score of the boosted trees on `neighbours` and a few event columns into a small logistic regression.
"""
from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark.datasets.figraph import load
from benchmark.metrics.ranking import evaluate
from benchmark.temporal.spread import EVENT_NAMES, Spread, build, past_events, rewire, split

HEADLINE_YEARS = (2020, 2021)
DELAYS = (0, 1, 2)
SEEDS = (0, 1, 2)
REWIRED = {"boosted": 10, "logistic": 10, "stacked": 200}
BOOSTED = dict(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, max_features=0.2)
LOGISTIC = dict(alpha=1000.0, max_iter=2000)
STACK_EVENTS = [EVENT_NAMES.index(n) for n in ("count_any", "share_any", "count_related", "count_direct")]
BOOTSTRAP = 1000


def boosted(x, y, x_test):
    fits = (HistGradientBoostingClassifier(early_stopping=False, random_state=s, **BOOSTED).fit(x, y) for s in SEEDS)
    return np.mean([m.predict_proba(x_test)[:, 1] for m in fits], axis=0)


def logistic(x, y, x_test):
    fill = SimpleImputer(strategy="constant", fill_value=0.5, keep_empty_features=True)  # the middle rank
    m = make_pipeline(fill, StandardScaler(), LogisticRegression(**LOGISTIC)).fit(x, y)
    return m.predict_proba(x_test)[:, 1]


def small(x, y, x_test):
    m = make_pipeline(StandardScaler(), LogisticRegression(alpha=1.0)).fit(x, y)
    return m.predict_proba(x_test)[:, 1], m[-1].coef_[0]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))[:, None]


class Base:
    """Fits that do not see events. They depend only on which labels are known, so delays can share them."""

    def __init__(self, s: Spread):
        self.s, self.known = s, {}

    def __call__(self, last_label: int) -> dict[str, np.ndarray]:
        if last_label not in self.known:
            s, train = self.s, np.flatnonzero(self.s.year + 1 <= last_label)
            later = np.flatnonzero(s.year >= last_label)  # every row this model may be asked to score
            y, around, out = s.target[train], np.hstack([s.own, s.links, s.neighbours]), {}
            for name, fit in (("boosted", boosted), ("logistic", logistic)):
                for given, x in (("own", s.own), ("neighbours", around)):
                    out[name, given] = np.full(len(s.year), np.nan)
                    out[name, given][later] = fit(x[train], y, x[later])
            out["out of fold"] = np.full(len(s.year), np.nan)
            for a, b in GroupKFold(5).split(train, groups=s.company[train]):
                out["out of fold"][train[b]] = boosted(around[train[a]], y[a], around[train[b]])
            self.known[last_label] = out
        return self.known[last_label]


def run(s: Spread, base: Base, year: int, delay: int, rewired: bool) -> dict:
    """Scores of every method and input at the end of `year`. Rewired inputs give one row of scores per draw."""
    train, test = split(s, year, delay)
    y = s.target[train]
    shared = base(year - delay)
    around = np.hstack([s.own, s.links, s.neighbours])
    events = past_events(s, delay)
    out = {("count", "events"): events[test, EVENT_NAMES.index("count_any")]}

    for name, fit in (("boosted", boosted), ("logistic", logistic)):
        for given in ("own", "neighbours"):
            out[name, given] = shared[name, given][test]
        both = np.hstack([around, events])
        out[name, "events"] = fit(both[train], y, both[test])
        if rewired:
            draws = []
            for draw in range(REWIRED[name]):
                both = np.hstack([around, rewire(events, s.stratum, np.random.default_rng(draw))])
                draws.append(fit(both[train], y, both[test]))
            out[name, "rewired"] = np.array(draws)

    size = s.links[:, :1]
    left, right = np.hstack([logit(shared["out of fold"][train]), size[train]]), np.hstack([logit(out["boosted", "neighbours"]), size[test]])
    out["stacked", "neighbours"], _ = small(left, y, right)

    def stack(e):
        return small(np.hstack([left, e[train][:, STACK_EVENTS]]), y, np.hstack([right, e[test][:, STACK_EVENTS]]))

    out["stacked", "events"], coefficients = stack(events)
    if rewired:
        draws = [stack(rewire(events, s.stratum, np.random.default_rng(d)))[0] for d in range(REWIRED["stacked"])]
        out["stacked", "rewired"] = np.array(draws)
    seen = events[train, 0] > 0
    about = {
        "train_rows": len(train),
        "train_new_cases": int(y.sum()),
        "train_new_cases_with_past_event": int(y[seen].sum()),
        "test_rows": len(test),
        "test_new_cases": int(s.target[test].sum()),
        "stacked_coefficients": dict(zip(["base", "size"] + [EVENT_NAMES[i] for i in STACK_EVENTS], np.round(coefficients, 3).tolist())),
    }
    return {"scores": out, "test": test, "about": about}


def pooled(s: Spread, parts: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, float]:
    """Metrics within each year, averaged with the number of new cases as weight."""
    each = [evaluate(s.target[rows], score) for rows, score in parts]
    weight = [s.target[rows].sum() for rows, _ in parts]
    return {k: float(np.average([m[k] for m in each], weights=weight)) for k in each[0]}


def intervals(s: Spread, a, b) -> dict[str, list[float]]:
    """95% intervals of a - b for every metric, resampling companies."""
    rng = np.random.default_rng(0)
    companies = np.unique(np.concatenate([s.company[rows] for rows, _ in a]))
    place = [np.searchsorted(companies, s.company[rows]) for rows, _ in a]
    diffs = []
    for _ in range(BOOTSTRAP):
        times = np.bincount(rng.integers(0, len(companies), len(companies)), minlength=len(companies))
        pick = [np.repeat(np.arange(len(p)), times[p]) for p in place]
        if min(s.target[rows][i].sum() for (rows, _), i in zip(a, pick)) == 0:
            continue
        x, z = (pooled(s, [(rows[i], score[i]) for (rows, score), i in zip(part, pick)]) for part in (a, b))
        diffs.append([x[k] - z[k] for k in x])
    return dict(zip(x, np.percentile(diffs, [2.5, 97.5], axis=0).T.round(4).tolist()))


def main() -> None:
    started = time.time()
    s = build(load())
    base, runs = Base(s), {}
    for delay in DELAYS:
        for target_year in (2019, 2020, 2021, 2022):
            if target_year == 2019 and delay == 2:
                continue  # labels start in 2014: no training row can have a known past event
            runs[delay, target_year] = run(s, base, target_year - 1, delay, rewired=target_year in HEADLINE_YEARS)
            print(f"delay {delay} target {target_year} done after {time.time() - started:.0f} s", flush=True)

    records = []
    for delay in DELAYS:
        for label, years in (("2020-2021", HEADLINE_YEARS), ("2019", (2019,)), ("2022", (2022,))):
            if (delay, years[0]) not in runs:
                continue
            part = lambda key: [(runs[delay, t]["test"], runs[delay, t]["scores"][key]) for t in years]
            for method, given in runs[delay, years[0]]["scores"]:
                record = {"task": "B1", "delay": delay, "target_years": label, "method": method, "input": given}
                if given == "rewired":
                    n = REWIRED[method]
                    draws = [pooled(s, [(rows, score[d]) for rows, score in part((method, given))]) for d in range(n)]
                    record["metrics"] = {k: float(np.mean([m[k] for m in draws])) for k in draws[0]}
                    real = pooled(s, part((method, "events")))
                    record["draws"] = n
                    record["p_events_not_better"] = {k: (1 + sum(m[k] >= real[k] for m in draws)) / (1 + n) for k in real}
                else:
                    record["metrics"] = pooled(s, part((method, given)))
                if given == "events" and method != "count" and label == "2020-2021":
                    a, b = part((method, "events")), part((method, "neighbours"))
                    record["events_minus_neighbours_95"] = intervals(s, a, b)
                records.append(record)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "benchmark"], capture_output=True, text=True).stdout.strip())
    result = {
        "code": {"commit": commit, "uncommitted_changes": dirty, "python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "configuration": {"boosted": BOOSTED, "logistic": LOGISTIC, "stacked": "logistic, alpha=1", "seeds": SEEDS},
        "seconds": round(time.time() - started),
        "runs": [{"delay": d, "target_year": t, **r["about"]} for (d, t), r in runs.items()],
        "records": records,
    }
    Path("results").mkdir(exist_ok=True)
    Path("results/spread.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
