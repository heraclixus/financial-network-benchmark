"""FiGraph: Chinese listed companies and the entities they are linked to, 2014 to 2022.

    python -m benchmark.datasets.figraph          download, verify, convert to data/figraph/figraph.npz

A row of `x` is a company in a year. Links join entities, so a company has one entity index in all its years.
See cards/figraph.md for what the label means.
"""
from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COMMIT = "8bcdd67d8c6e1080354ac9068279407a6353d6c6"
URL = f"https://raw.githubusercontent.com/XiaoguangWang23/FiGraph/{COMMIT}/data"
YEARS = tuple(range(2014, 2023))
ROOT = Path("data/figraph")
LINK_TYPES = ("Audit", "Investment", "Related-party transaction", "Supply chain")

SHA256 = {
    "ListedCompanyFeatures772_2014.csv": "1585a05147783c77e6c637645b714e969fcd8302867c721ffc14b9668e652d1e",
    "ListedCompanyFeatures772_2015.csv": "be92f0992f46c93189b3b934eae4d63a56348a189f810c423c034fa907fbd8d8",
    "ListedCompanyFeatures772_2016.csv": "97e31f8d9df63ad9f5cd67df3f49a6c7dc990df46803b0f4b455043c3a2ee63e",
    "ListedCompanyFeatures772_2017.csv": "7077f3e85d5306710388e1bfee85c8980777feb207e9ab993b422f863f471c59",
    "ListedCompanyFeatures772_2018.csv": "1d67342e63e0d057d7c3cb879c6e060e4573db7c494e7cfaee2317611584dc3b",
    "ListedCompanyFeatures772_2019.csv": "17727402fad7bb04dad9784726200b58bbb91f38762c257f2f4d4f9a98b95726",
    "ListedCompanyFeatures772_2020.csv": "a831a9680fa4f25e340792c694d736357872cc98bc4e46bf59b7e0859c1d5a32",
    "ListedCompanyFeatures772_2021.csv": "9d7b7919bad48f2f24cc850b4dbde182b4972c7001e2ca64c7a0423bcbb21578",
    "ListedCompanyFeatures772_2022.csv": "9c9f4e89536eb104ccb606a8efdd9c04a70c314050db89b7a6d487f52673b781",
    "edges2014.csv": "7e29b9625a5335a19ded12f7ec412059e83d97299a774b58f943154c9bcd8813",
    "edges2015.csv": "bed77023c2e242e497584bdd97507b5d7af3c7c6e43c0a939945a65c0a8e06d0",
    "edges2016.csv": "07289a3c3ce9ccd4a4eefafcf1b0e49a8cebf61ec734ff34665854be11b0e927",
    "edges2017.csv": "32bd27b2ed4f002724a7ac2f69b71028eb3dfcbd726c45ee636a1000cbeda0d4",
    "edges2018.csv": "4230a06071d847fc4d247d93a5304294ba3d35c29655469246d64eadabdcdcb1",
    "edges2019.csv": "53b5ffa0a103209f76ae921f953ebc1896656eadd486e7d70b9bade27ed83b84",
    "edges2020.csv": "f195670e273edb9db5777b24a367e2422c37a3cf5614dc08d21f0f6c7708d62a",
    "edges2021.csv": "9c71213d75a2d7aa91b961e7c966c6510ab33a1b4d11aa1b9b6f582c79f6daf3",
    "edges2022.csv": "c8151a13a7e39b93935509e95d45a1a464a6185c7aeb9b7ad673075d31c46029",
}

# Per-share ratios that divide by the company's *latest* share capital according to FeaturesDescription.xlsx.
# "Latest" may mean the day the data was exported, so they may carry information from after the year.
MAYBE_NOT_AS_OF = tuple(
    "F082602B F090102B F090102C F090104B F090104C F090202B F090202C F092602B F092602C F090302B F090302C F090402B "
    "F090402C F090502B F090502C F090602B F090602C F090702B F090702C F090802B F090802C F090902B F090902C F091002A "
    "F091102A F091202A F091302A F091402A F091502A F091602A F091702A F091802B F091802C F091902B F091902C F092002B "
    "F092002C F092102B F092102C F092202B F092202C F092302B F092302C F092103B F092103C F110302B".split()
)


@dataclass
class FiGraph:
    x: np.ndarray  # (rows, 771) float32, NaN where the source is empty
    feature_names: np.ndarray
    industry: np.ndarray  # (rows,) industry code, e.g. C27
    y: np.ndarray  # (rows,) 1 labeled fraud that year, 0 not
    node_time: np.ndarray  # (rows,) year
    group: np.ndarray  # (rows,) entity index of the company
    edge_index: np.ndarray  # (2, links) entity indices, undirected, stored once
    edge_time: np.ndarray  # (links,) year
    edge_type: np.ndarray  # (links,) index into LINK_TYPES
    entity_names: np.ndarray  # source ids; the first letter is the kind: L listed company, A auditor, H, O, U


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def download(root: Path = ROOT) -> None:
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        path = raw / name
        if not path.exists():
            year = name[-8:-4]
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{URL}/{year}/{name}", partial)
            partial.rename(path)
        if _sha256(path) != expected:
            raise ValueError(f"{path} does not match its checksum; delete it and download again")


def convert(root: Path = ROOT) -> Path:
    raw = root / "raw"
    rows = pd.concat(
        [pd.read_csv(raw / f"ListedCompanyFeatures772_{y}.csv", low_memory=False) for y in YEARS], ignore_index=True
    )
    links = pd.concat(
        [
            pd.read_csv(raw / f"edges{y}.csv", header=None, names=["u", "v", "kind"], encoding="utf-8-sig").assign(year=y)
            for y in YEARS
        ],
        ignore_index=True,
    )
    entities = np.array(sorted(set(rows["nodeID"]) | set(links["u"]) | set(links["v"])))
    index = pd.Series(np.arange(len(entities)), index=entities)
    features = rows.drop(columns=["nodeID", "Year", "Label", "IndustryCodeC"])
    out = root / "figraph.npz"
    np.savez_compressed(
        out,
        x=features.to_numpy(np.float32),
        feature_names=np.array(features.columns, dtype=str),
        industry=rows["IndustryCodeC"].fillna("").to_numpy(dtype=str),
        y=rows["Label"].to_numpy(np.int8),
        node_time=rows["Year"].to_numpy(np.int16),
        group=index[rows["nodeID"]].to_numpy(np.int32),
        edge_index=np.stack([index[links["u"]].to_numpy(np.int32), index[links["v"]].to_numpy(np.int32)]),
        edge_time=links["year"].to_numpy(np.int16),
        edge_type=links["kind"].map({k: i for i, k in enumerate(LINK_TYPES)}).to_numpy(np.int8),
        entity_names=entities.astype(str),
    )
    return out


def load(root: Path = ROOT) -> FiGraph:
    path = root / "figraph.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run: python -m benchmark.datasets.figraph")
    with np.load(path) as z:
        return FiGraph(**{k: z[k] for k in z.files})


if __name__ == "__main__":
    download()
    print(convert())
