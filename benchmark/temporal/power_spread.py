"""Positive control for task B1: would the stacked test find a spread effect if there were one?

    python -m benchmark.temporal.power_spread     writes results/spread_power.json

New cases are redrawn. Each year keeps its number of cases, and a company's chance is its estimated risk from its
own features, times `ratio` if a linked company has a past event known under the delay. Then the headline test is
run on the redrawn cases: stacked model, target years 2020 and 2021, events against rewired events. To keep this
cheap the base score is the logistic regression on own features, not the boosted trees.
"""
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from benchmark.datasets.figraph import load
from benchmark.temporal.run_spread import HEADLINE_YEARS, STACK_EVENTS, logistic, logit, pooled, small
from benchmark.temporal.spread import EVENT_NAMES, build, past_events, rewire, split

REPEATS, DRAWS = 40, 39
EXPOSURE = {"any linked company": "count_any", "related-party links": "count_related"}


def setup():
    global S, RISK
    warnings.simplefilter("ignore")
    S = build(load())
    RISK = logistic(S.own, S.target, S.own)


def once(job):
    exposure, delay, ratio, seed = job
    rng = np.random.default_rng([seed, delay, int(100 * ratio)])
    events = past_events(S, delay)
    exposed = events[:, EVENT_NAMES.index(EXPOSURE[exposure])] > 0
    target = np.zeros_like(S.target)
    for year in np.unique(S.year):
        rows = np.flatnonzero(S.year == year)
        chance = RISK[rows] * np.where(exposed[rows], ratio, 1.0)
        target[rng.choice(rows, S.target[rows].sum(), replace=False, p=chance / chance.sum())] = 1
    real, S.target = S.target, target
    try:
        parts = {k: [] for k in ["base", "events"] + list(range(DRAWS))}
        for year in HEADLINE_YEARS:
            train, test = split(S, year - 1, delay)
            fold = np.zeros(len(train))
            for a, b in GroupKFold(5).split(train, groups=S.company[train]):
                fold[b] = logistic(S.own[train[a]], target[train[a]], S.own[train[b]])
            score = logistic(S.own[train], target[train], S.own[test])
            left, right = np.hstack([logit(fold), S.links[train, :1]]), np.hstack([logit(score), S.links[test, :1]])
            parts["base"].append((test, small(left, target[train], right)[0]))
            for k in ["events"] + list(range(DRAWS)):
                e = events if k == "events" else rewire(events, S.stratum, np.random.default_rng([seed, k]))
                e = e[:, STACK_EVENTS]
                parts[k].append((test, small(np.hstack([left, e[train]]), target[train], np.hstack([right, e[test]]))[0]))
        auroc = {k: pooled(S, v)["auroc"] for k, v in parts.items()}
    finally:
        S.target = real
    p = (1 + sum(auroc[d] >= auroc["events"] for d in range(DRAWS))) / (1 + DRAWS)
    return auroc["events"] - auroc["base"], p


def main():
    table = []
    with ProcessPoolExecutor(6, initializer=setup) as pool:
        for exposure in EXPOSURE:
            for delay in (0, 2):
                for ratio in (1.0, 1.5, 2.0, 3.0):
                    out = np.array(list(pool.map(once, [(exposure, delay, ratio, i) for i in range(REPEATS)])))
                    row = {"exposure": exposure, "delay": delay, "planted_ratio": ratio, "repeats": REPEATS,
                           "mean_auroc_gain": round(float(out[:, 0].mean()), 4), "found_at_p_0.05": float((out[:, 1] <= 0.05).mean())}
                    table.append(row)
                    print(row, flush=True)
    Path("results/spread_power.json").write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    sys.exit(main())
