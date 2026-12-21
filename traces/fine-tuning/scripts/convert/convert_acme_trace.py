"""Convert AcmeTrace Seren SFT jobs into a CSV for `kavier training --input_csv`."""

from pathlib import Path

import pandas as pd

MODEL_NAME = "llama-7b"
METHOD = "full"
GPU_MODEL = "NVIDIA-A100-SXM4-80GB"
TOKENS_PER_SAMPLE = 2048
BATCH_SIZE = 4

FT_DIR = Path(__file__).resolve().parents[2]
INPUT = FT_DIR / "data/raw/acme_trace/acme_trace_seren.csv"
OUTPUT = FT_DIR / "data/converted/acme_trace/acme_trace_seren.csv"

df = pd.read_csv(INPUT)
df = df[(df["type"] == "SFT") & (df["gpu_num"] > 0)]

kavier = pd.DataFrame({
    "model_name": MODEL_NAME,
    "method": METHOD,
    "gpu_model": GPU_MODEL,
    "tokens_per_sample": TOKENS_PER_SAMPLE,
    "batch_size": BATCH_SIZE,
    "number_gpus": df["gpu_num"] // df["node_num"],  # Kavier's number_gpus is per node
    "number_nodes": df["node_num"],
})

out = pd.concat([kavier, df.drop(columns=["gpu_num", "node_num"])], axis=1)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(OUTPUT, index=False)
print(f"Wrote {len(out)} rows to {OUTPUT}")
