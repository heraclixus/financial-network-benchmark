# FiGraph

| | |
|---|---|
| Source | https://github.com/XiaoguangWang23/FiGraph, pinned to commit `8bcdd67`; paper https://doi.org/10.1145/3701716.3715301 |
| Licence | CC BY-NC 4.0: non-commercial use, with attribution. Not redistributed here |
| Node | 5,254 listed Chinese companies (`L`), plus auditors (`A`) and other entities without features (`H`, `O`, `U`): 236,692 in all |
| Row | a company in a year, 33,664 rows, 2014 to 2022 |
| Link | undirected, per year, 1,040,997 in all: investment, related-party transaction, audit, supply chain |
| Features | 771 numbers from financial statements and ratios, plus an industry code. 22% of the values are missing |
| Label | 1,559 positive rows (4.6%) from 564 companies |
| Checksums | in `benchmark/datasets/figraph.py`, for every source file |

**Who labeled, on what evidence.** Regulators. Companies named in penalty announcements of the CSRC and of the
Shanghai and Shenzhen exchanges for financial fraud. Known to us from a search extract of the paper; to be read in
the original.

**What normal means.** No penalty announced when the data was made. The share of positive rows falls from 6.3% in
2018 to 2.4% in 2022, as expected if recent cases are not penalized yet.

**Does the rule use the links?** Not that we know.

**Does one entity own many labels?** Yes. 68% of positive rows are followed by a positive row of the same company.
Use `group` for splits.

**Does the label have a date?** A year. Whether it is the year of the offence or of the penalty is not settled, and
neither is the date on which the label became known.

**Watch out**
- 46 features divide by the company's *latest* share capital. If that means the day of export, they carry
  information from after the year. They are listed as `MAYBE_NOT_AS_OF` and left out of time-ordered tasks.
- Some columns exist only from 2018 or 2019 on, when accounting rules changed, so missing values give the year
  away. Compare companies within a year.
- The annual reports' text (`MDA_*.xlsx`) is not converted.
