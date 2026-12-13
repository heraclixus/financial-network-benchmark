"""Is the Berka bank data a network, and do overdrafts give the loan outcome away? (DESIGN.md 7.4)

usage: python pilot/berka_network.py <folder with trans.csv and loan.csv>
"""
import collections
import csv
import sys


def rows(name):
    return csv.DictReader(open(f"{sys.argv[1]}/{name}.csv", encoding="utf-8", errors="replace"), delimiter=";")


pairs, negative = set(), set()
for r in rows("trans"):
    partner = r["account"].strip()
    if partner and partner != "0":
        pairs.add((r["account_id"], r["bank"], partner))
    if float(r["balance"]) < 0:
        negative.add(r["account_id"])
shared = collections.Counter((bank, partner) for _, bank, partner in pairs)
print("partner accounts", len(shared), "shared by two or more customers", sum(v > 1 for v in shared.values()))
for name, codes in (("bad loans (B, D)", "BD"), ("good loans (A, C)", "AC")):
    ids = [r["account_id"] for r in rows("loan") if r["status"] in codes]
    print(name, len(ids), "with a negative balance at some point", sum(a in negative for a in ids))
