"""Do companies linked to a past fraud case get labeled more often the next year? (DESIGN.md 7.1)

usage: python pilot/figraph_spread.py <FiGraph>/data
"""
import collections
import csv
import random
import sys

csv.field_size_limit(10**9)
YEARS = range(2014, 2023)
NOT_AUDIT = ("Investment", "Related-party transaction", "Supply chain")
RELATED = ("Related-party transaction",)


def node(s):
    return s.split(".")[0]


def load(root):
    label, industry, links = {}, {}, {}
    for y in YEARS:
        label[y] = {}
        with open(f"{root}/{y}/ListedCompanyFeatures772_{y}.csv", encoding="utf-8-sig", errors="replace") as f:
            for r in csv.DictReader(f):
                label[y][node(r["nodeID"])] = int(float(r["Label"]))
                industry[y, node(r["nodeID"])] = r["IndustryCodeC"][:1]
        links[y] = collections.defaultdict(lambda: collections.defaultdict(set))
        with open(f"{root}/{y}/edges{y}.csv", encoding="utf-8-sig", errors="replace") as f:
            for u, v, kind in csv.reader(f):
                u, v = node(u), node(v)
                if u != v:
                    links[y][kind][u].add(v)
                    links[y][kind][v].add(u)
    return label, industry, links


def ever_positive(label, until):
    return {c for y in YEARS if y <= until for c, l in label[y].items() if l}


def linked_companies(label, links, y, company, kinds, cap=20):
    """Companies linked directly, or through one other entity that has at most `cap` links."""
    out = set()
    for kind in kinds:
        adj = links[y][kind]
        for m in adj.get(company, ()):
            if m in label[y]:
                out.add(m)
            elif len(adj[m]) <= cap:
                out |= {v for v in adj[m] if v in label[y]}
    return out - {company}


def ratio(strata):
    """Mantel-Haenszel risk ratio over strata of (exposed, outcome)."""
    num = den = 0
    for v in strata.values():
        n1 = sum(1 for x, _ in v if x)
        n0 = len(v) - n1
        if n1 and n0:
            num += sum(z for x, z in v if x) * n0 / len(v)
            den += sum(z for x, z in v if not x) * n1 / len(v)
    return num / den if den else float("nan")


def spread(label, industry, links, kinds, delay, draws=500):
    strata = collections.defaultdict(list)
    for y in range(2014 + delay, 2022):
        past, known = ever_positive(label, y), ever_positive(label, y - delay)
        for c in label[y]:
            if c in past or c not in label[y + 1]:
                continue
            s = linked_companies(label, links, y, c, kinds)
            if s:
                size = len(s) if len(s) <= 10 else 10 + min(40, (len(s) - 10) // 5)
                strata[y, size, industry[y, c]].append((bool(s & known), label[y + 1][c]))
    observed, rng, above = ratio(strata), random.Random(2), 0
    for _ in range(draws):
        shuffled = {}
        for k, v in strata.items():
            z = [b for _, b in v]
            rng.shuffle(z)
            shuffled[k] = [(a, b) for (a, _), b in zip(v, z)]
        above += ratio(shuffled) >= observed
    rows = [r for v in strata.values() for r in v]
    return sum(z for x, z in rows if x), sum(z for _, z in rows), observed, (above + 1) / (draws + 1)


if __name__ == "__main__":
    label, industry, links = load(sys.argv[1])
    print("target year, at risk, new cases")
    for y in range(2014, 2022):
        past = ever_positive(label, y)
        risk = [c for c in label[y] if c not in past and c in label[y + 1]]
        print(y + 1, len(risk), sum(label[y + 1][c] for c in risk))
    print("links, delay, new cases among exposed / all, ratio, p")
    for name, kinds, delays in (("all but audit", NOT_AUDIT, (0, 1, 2, 3)), ("related-party", RELATED, (0, 2))):
        for d in delays:
            e, a, r, p = spread(label, industry, links, kinds, d)
            print(f"{name}, {d}, {e}/{a}, {r:.2f}, {p:.3f}")
