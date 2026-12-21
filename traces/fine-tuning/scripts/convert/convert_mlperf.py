"""Convert MLPerf Training Llama 2 70B LoRA results into CSVs for `kavier training --input_csv`."""

import json
from pathlib import Path

import pandas as pd

MODEL_NAME = "llama2-70b"
METHOD = "lora"
TOKENS_PER_SAMPLE = 8192

GPU_NAMES = {
    "NVIDIA H100-SXM5-80GB": "H100-SXM",
    "NVIDIA H100-SXM-80GB": "H100-SXM",
    "NVIDIA H200-SXM5-141GB": "H200 SXM",
    "NVIDIA L40S": "L40S",
    "NVIDIA A100-SXM4-80GB": "NVIDIA-A100-SXM4-80GB",
    "NVIDIA H200-NVL-141GB": "H200-NVL",
    "NVIDIA Blackwell GPU (B200-SXM-180GB)": "B200-SXM",
    "NVIDIA Blackwell Ultra GPU (B300-SXM-270GB)": "B300-SXM",
    "NVIDIA Blackwell GPU (GB200)": "GB200",
    "NVIDIA Blackwell Ultra GPU (GB300)": "GB300",
    "NVIDIA Hopper GPU (GH200)": "GH200",
    "NVIDIA Rubin GPU": "Rubin",
    "Intel(R) Gaudi(R) 2 AI Accelerator": "Gaudi2",
}

FT_DIR = Path(__file__).resolve().parents[2]
RAW = FT_DIR / "data/raw/mlperf"
OUT = FT_DIR / "data/converted/mlperf"


def short_gpu(name):
    if name.startswith("AMD Instinct "):
        return name.split()[2]  # "AMD Instinct MI325X 256GB HBM3E DLC" -> "MI325X"
    return GPU_NAMES.get(name, name)  # unknown names are kept as-is


def parse_log(path):
    events = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":::MLLOG " in line:  # some logs prefix lines with a rank, e.g. "  0: :::MLLOG {...}"
            try:
                event = json.loads(line.split(":::MLLOG ", 1)[1])
            except json.JSONDecodeError:
                continue  # one v4.1 Lambda log has a garbled line
            events[event["key"]] = event  # the last event of each key wins
    return events


OUT.mkdir(parents=True, exist_ok=True)
for round_dir in sorted(RAW.glob("training_results_v*")):
    round_name = round_dir.name.removeprefix("training_results_")
    rows = []
    for result in sorted(round_dir.glob("*/results/*/llama2_70b_lora/result_*.txt")):
        vendor, system_dir = result.parts[-5], result.parts[-3]
        system = json.loads((round_dir / vendor / "systems" / f"{system_dir}.json").read_text(encoding="utf-8"))
        gpus = int(system["accelerators_per_node"])
        nodes = int(system["number_of_nodes"])

        log = parse_log(result)
        global_batch_size = log["global_batch_size"]["value"]
        # A few aborted runs lack the final eval or run_stop; keep them with empty values.
        samples = log["eval_accuracy"]["metadata"]["samples_count"] if "eval_accuracy" in log else None
        minutes = (log["run_stop"]["time_ms"] - log["run_start"]["time_ms"]) / 60000 if "run_stop" in log else None
        rows.append({
            "model_name": MODEL_NAME,
            "method": METHOD,
            "gpu_model": short_gpu(system["accelerator_model_name"]),
            "tokens_per_sample": TOKENS_PER_SAMPLE,
            "batch_size": max(1, global_batch_size // (gpus * nodes)),
            "number_gpus": gpus,
            "number_nodes": nodes,
            "total_tokens": samples * TOKENS_PER_SAMPLE if samples is not None else None,
            "global_batch_size": global_batch_size,
            "gradient_accumulation_steps": log["gradient_accumulation_steps"]["value"],
            "time_to_train_min": minutes,
            "vendor": vendor,
            "system_dir": system_dir,
            "run": result.stem.removeprefix("result_"),
        })

    output = OUT / f"training_llama2_lora_{round_name}.csv"
    pd.DataFrame(rows).convert_dtypes().to_csv(output, index=False, encoding="utf-8")
    print(f"Wrote {len(rows)} rows to {output}")
