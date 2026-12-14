"""Turn a graph saved by DGL into plain arrays. DGL has no build for the benchmark's Python, so this runs on its own:

    uv run --no-project --python 3.11 --with torch==2.1.2 --with dgl==1.1.3 --with "numpy<2" --with "setuptools<70" --with packaging \\
        python benchmark/datasets/convert_dgl.py <file> <out.npz>

Written: every node array under its name, and edges_<type> (2, E) as stored. Sources:
- T-Finance: tfinance in dataset/tfinance.zip of https://drive.google.com/drive/folders/1PpNwvZx_YRSCDiHaBUmRIS3x1rZR7fMr
- FDCompCN: comp.dgl in https://raw.githubusercontent.com/Split-GNN/SplitGNN/32fbdb836781d5c02523844a7079425f89be8831/data/FDCompCN.zip
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
from dgl.data.utils import load_graphs

SHA256 = {
    "tfinance": "b7d853ec4079e9f7137c03f78a044b1c33d0ff5ed6caa297b895542a7c8e3700",
    "comp.dgl": "e252b9a6b619b28a7bf6d9f5b16aacc232d43207d87ac26cd5160fb0d8a98baa",
}
source = Path(sys.argv[1])
with open(source, "rb") as f:
    if hashlib.file_digest(f, "sha256").hexdigest() != SHA256[source.name]:
        sys.exit(f"{source} is not the file this benchmark uses")

g = load_graphs(str(source))[0][0]
out = {k: v.numpy() for k, v in g.ndata.items()}
for kind in g.etypes:
    u, v = g.edges(etype=kind, order="eid")
    out[f"edges_{kind}"] = np.stack([u.numpy(), v.numpy()])
np.savez(sys.argv[2], **out)
for k, v in out.items():
    print(k, v.shape, v.dtype)
