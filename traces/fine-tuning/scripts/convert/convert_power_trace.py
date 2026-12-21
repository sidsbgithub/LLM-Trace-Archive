"""Convert the LLM power-trace JSON bundles into one CSV row per run for `kavier training --input_csv`."""

import json
from pathlib import Path

import pandas as pd

# Substring of the lowercased `model` string -> Kavier model name.
MODEL_NAMES = {
    "llama-2-7b": "llama-7b",
    "llama-2-13b": "llama-13b",
    "llama-2-70b": "llama2-70b",
    "llama-3-8b": "llama3-8b",
    "llama-3-70b": "llama3-70b",
    "llama-3.1-8b": "llama3.1-8b",
    "llama-3.1-70b": "llama3.1-70b",
    "mistral-7b": "mistral-7b-v0.1",
    "mixtral-8x7b": "mixtral-8x7b-instruct-v0.1",
    "qwen3-8b": "qwen3-8b",
    "qwen3-30b-a3b": "qwen3-30b-a3b",
    "qwen3-32b": "qwen3-32b",
}

# `gpu_type` lowercased without spaces/hyphens -> Kavier GPU name.
GPU_NAMES = {
    "h200": "H200 SXM",
    "h100": "H100-SXM",
    "a100": "NVIDIA-A100-SXM4-80GB",
    "l40s": "L40S",
}

FT_DIR = Path(__file__).resolve().parents[2]
RAW = FT_DIR / "data/raw/power_trace"
OUTPUT = FT_DIR / "data/converted/power_trace/power_trace.csv"


def kavier_model(model):
    for key, name in MODEL_NAMES.items():
        if key in model.lower():
            return name
    # No Kavier spec: use the short lowercase name, e.g. "google/gemma-3-4b-it" -> "gemma-3-4b-it".
    return model.split("/")[-1].lower()


def kavier_gpu(gpu):
    return GPU_NAMES.get(gpu.lower().replace(" ", "").replace("-", ""), gpu)


rows = []
for bundle in sorted(RAW.glob("*/bundles/*.json")):
    for entry in json.loads(bundle.read_text(encoding="utf-8")).values():
        run = entry["run"]
        if run["workload_type"] != "Training":  # skip inference (vLLM serving) runs
            continue
        rows.append({
            "model_name": kavier_model(run["model"]),
            "method": run["method"].lower(),
            "gpu_model": kavier_gpu(run["gpu_type"]),
            "tokens_per_sample": run["sequence_length"],
            "batch_size": run["microbatch_size"],
            "number_gpus": run["gpu_count"],
            "number_nodes": 1,
            # Lists (e.g. missing_fields) are written as JSON.
            **{k: json.dumps(v) if isinstance(v, list) else v for k, v in run.items()},
            # `method` is both a Kavier and an original column; keep one, lowercased.
            "method": run["method"].lower(),
        })

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).convert_dtypes().to_csv(OUTPUT, index=False, encoding="utf-8")
print(f"Wrote {len(rows)} rows to {OUTPUT}")
