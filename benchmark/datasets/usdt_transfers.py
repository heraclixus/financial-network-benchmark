"""Keep the USDT transfers of a hosted copy of all Ethereum transfers, one small file per source file.

    uv run --group usdt python -m benchmark.datasets.usdt_transfers <folder> <first month> <last month>      data/usdt/transfers 2022-01 2025-10

Source: BlockDB/ETH-and-ERC20-Transfers-Ethereum-Cryptocurrency-Data on Hugging Face, CC BY 4.0, about 12 GB a month, read
over the network; the columns needed are fetched. The site allows 3,000 requests in five minutes for one internet address, which a whole
department may share, so every file is looked up once and then read from the storage it points to. Written: block, position in the block, from, to, amount in millionths of a USDT.
The copy's time column is off by a factor of 1000, so time is the block number. Files already there are skipped.
"""
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import duckdb

REPO = "BlockDB/ETH-and-ERC20-Transfers-Ethereum-Cryptocurrency-Data"
USDT = "dac17f958d2ee523a2206206994597c13d831ec7"


class Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def storage(url: str) -> str:
    """Where a file is kept. Waits as long as the site asks when there were too many requests."""
    while True:
        try:
            urllib.request.build_opener(Stay).open(urllib.request.Request(url, method="HEAD"))
            return url
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                to = e.headers["Location"]
                return to if to.startswith("http") else storage("https://huggingface.co" + to)
            if e.code != 429:
                raise
            time.sleep(int(e.headers.get("Retry-After", 300)) + 5)


def main(folder: str, first: str, last: str) -> None:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    pinned = out / "revision.txt"
    if not pinned.exists():
        pinned.write_text(json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{REPO}"))["sha"] + "\n")
    revision = pinned.read_text().strip()
    tree = json.load(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{REPO}/tree/{revision}/data?recursive=true&limit=1000"))
    db = duckdb.connect()
    db.execute("INSTALL httpfs; LOAD httpfs; SET threads=8; SET memory_limit='24GB'; SET http_retries=8; SET allow_asterisks_in_http_paths=true; SET preserve_insertion_order=false")
    for path in sorted(f["path"] for f in tree if f["type"] == "file" and f["path"].endswith(".parquet")):
        year, month = re.search(r"year=(\d+)/month=(\d+)", path).groups()
        target = out / f"{year}-{month}-{Path(path).stem}.parquet"
        if not first <= f"{year}-{month}" <= last or target.exists():
            continue
        begin, part = time.time(), target.with_suffix(".part")
        place = storage(f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{path}").replace("'", "''")
        db.execute(f"""COPY (SELECT block_number AS block, log_index AS position, from_address AS a, to_address AS b, CAST(amount_raw AS BIGINT) AS amount
                   FROM read_parquet('{place}', hive_partitioning=false)
                   WHERE token_address = '{USDT}' AND transfer_type = 2 ORDER BY block, position) TO '{part}' (FORMAT parquet, COMPRESSION zstd)""")
        part.rename(target)
        rows, low, high = db.execute(f"SELECT count(*), min(block), max(block) FROM '{target}'").fetchone()
        print(f"{target.name}: {rows} transfers, blocks {low} to {high}, {target.stat().st_size / 1e6:.0f} MB, {time.time() - begin:.0f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
