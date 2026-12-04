"""Filter rows with type == "SFT" from acme_trace_*.csv into parsed_data/acme_trace."""
import glob
import os

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
IN_DIR = os.path.join(ROOT, "raw_data", "acme_trace")
OUT_DIR = os.path.join(ROOT, "parsed_data", "acme_trace")

os.makedirs(OUT_DIR, exist_ok=True)

for path in sorted(glob.glob(os.path.join(IN_DIR, "acme_trace_*.csv"))):
    df = pd.read_csv(path)
    sft = df[df["type"] == "SFT"].copy()
    # Both Acme clusters (Seren, Kalos) use 8x A100-SXM 80GB per node (NSDI'24 paper, arXiv 2403.07648).
    sft["gpu"] = "A100"
    out = os.path.join(OUT_DIR, os.path.basename(path))
    sft.to_csv(out, index=False)
    print(f"{os.path.basename(path)}: {len(sft)}/{len(df)} SFT rows -> {out}")
