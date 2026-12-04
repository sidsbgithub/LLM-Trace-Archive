"""Read all training bundles from raw_data/power_trace into parsed_data/power_trace/power_trace.csv (one row per run)."""
import glob
import json
import os
import re

import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
IN_DIR = os.path.join(ROOT, "raw_data", "power_trace", "LLM-Power-Trace-Representative-v2", "bundles")
OUT_DIR = os.path.join(ROOT, "parsed_data", "power_trace")

# Provenance / QA / release bookkeeping fields, not workload characteristics.
DROP = {
    "data_release", "source_family", "duplicate_warning", "gpu_count_mismatch",
    "missing_fields", "quality_checks_present", "quality_status", "data_status",
    "dataset_name", "trace_path", "power_aggregation", "logging_method",
    "has_clock_telemetry", "has_stage_labels", "has_temperature_telemetry",
    "has_utilization_telemetry",
}



def degree(parallelism, name):
    m = re.search(rf"{name}=(\d+)", str(parallelism))
    return int(m.group(1)) if m else None


def fill_global_batch_size(run):
    """global_batch_size = microbatch_size * grad_accum_steps * data-parallel degree."""
    if run.get("global_batch_size") is not None:
        return
    micro, accum = run.get("microbatch_size"), run.get("grad_accum_steps")
    if micro is None or accum is None:
        return
    par = run.get("parallelism")
    dp = degree(par, "DP")
    if dp is None:
        # e.g. "TP (4 GPUs)": DP is whatever GPUs remain after TP/PP (1 if unknown).
        model_par = (degree(par, "TP") or 1) * (degree(par, "PP") or 1)
        gpus = run.get("gpu_count")
        dp = max(gpus // model_par, 1) if gpus else 1
    run["global_batch_size"] = micro * accum * dp


rows = []
for path in sorted(glob.glob(os.path.join(IN_DIR, "*training*.json"))):
    with open(path) as f:
        for run in json.load(f).values():
            rec = {k: v for k, v in run["run"].items() if k not in DROP}
            fill_global_batch_size(rec)
            rows.append(rec)

df = pd.DataFrame(rows)
os.makedirs(OUT_DIR, exist_ok=True)
out = os.path.join(OUT_DIR, "power_trace.csv")
df.to_csv(out, index=False)
print(f"{len(df)} training runs, {len(df.columns)} columns -> {out}")
