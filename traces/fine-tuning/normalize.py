"""Normalize data/parsed/<source>/*.csv to Kavier's training input schema.

Output: data/normalized/<source>/<same name>.csv. No source column is dropped:
columns are renamed or normalized in place, everything else is carried through.

Run (from traces/fine-tuning):
    PYTHONPATH=../../external/kavier/src .venv/bin/python normalize.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PARSED = HERE / "data" / "parsed"
OUT = HERE / "data" / "normalized"

KAVIER_COLS = [
    "model_name", "method", "gpu_model", "tokens_per_sample",
    "batch_size", "number_gpus", "number_nodes",
]
META_COLS = ["source", "trace", "job_id"]
TS_FMT = "%Y-%m-%d %H:%M:%S+00:00"

GPU_MAP = {
    "A100": "A100-80GB",
    "H100": "H100-SXM",
    "H200": "H200 SXM",
    "L40S": "L40S",
}

MODEL_MAP = {
    "Qwen/Qwen3-32B": "qwen3-32b",
    "Qwen/Qwen3-8B": "qwen3-8b",
    "Qwen/Qwen3-30B-A3B": "qwen3-30b-a3b",
    "meta-llama/Llama-2-70b-chat-hf": "llama2-70b",
    "meta-llama/Llama-2-13b-chat-hf": "Llama-2-13B",
    "meta-llama/Meta-Llama-3-8B-Instruct": "llama3-8b",
    "meta-llama/Meta-Llama-3-70B-Instruct": "llama3-70b",
    "meta-llama/Llama-3.1-8B-Instruct": "llama3.1-8b",
    "meta-llama/Llama-3.1-70B-Instruct": "llama3.1-70b",
    "mistralai/Mistral-7B-Instruct-v0.1": "mistral-7b-v0.1",
    "mistralai/Mixtral-8x7B-Instruct-v0.1": "mixtral-8x7b-instruct-v0.1",
}

STATE_MAP = {"success": "COMPLETED", "no_run_stop": "FAILED"}
VALID_STATES = {"COMPLETED", "FAILED", "CANCELLED", "PREEMPTED", "NODE_FAIL"}
IDLE_MAX_RUNTIME_S, IDLE_MAX_W_PER_GPU = 1200, 115

ACME_RENAMES = {
    "gpu": "gpu_model", "node_num": "number_nodes", "gpu_num": "_total_gpus",
    "duration": "train_runtime", "queue": "queue_time",
}
MLPERF_RENAMES = {
    "gpu": "gpu_model", "num_gpus": "_total_gpus", "num_nodes": "number_nodes",
    "time_to_train_s": "train_runtime", "status": "state",
    "run_start_ms": "start_time", "run_stop_ms": "end_time",
}
POWER_RENAMES = {
    "model": "model_name", "gpu_type": "gpu_model", "gpu_count": "number_gpus",
    "sequence_length": "tokens_per_sample", "microbatch_size": "batch_size",
    "duration_observed_s": "train_runtime", "total_energy_wh": "energy_wh",
    "mean_power_per_gpu_w": "gpu_power_watts",
}

unmapped_models: set[str] = set()
unmapped_gpus: set[str] = set()


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace("", pd.NA), errors="coerce")


def fmt_num(s: pd.Series) -> pd.Series:
    """Numeric -> string, integer-valued floats without '.0', NaN -> ''."""
    n = num(s)
    return n.map(lambda v: "" if pd.isna(v) else str(int(v)) if float(v).is_integer() else repr(float(v)))


def fmt_ts(s: pd.Series, epoch_ms: bool = False) -> pd.Series:
    if epoch_ms:
        t = pd.to_datetime(num(s), unit="ms", utc=True, errors="coerce")
    else:
        t = pd.to_datetime(s.replace("", pd.NA), utc=True, errors="coerce")
    return t.dt.strftime(TS_FMT).fillna("")


def map_gpu(s: pd.Series) -> pd.Series:
    unmapped_gpus.update(v for v in s.unique() if v and v not in GPU_MAP)
    return s.map(lambda v: GPU_MAP.get(v, v))


def map_model(s: pd.Series) -> pd.Series:
    unmapped_models.update(v for v in s.unique() if v and v not in MODEL_MAP)
    return s.map(lambda v: MODEL_MAP.get(v, v))


def per_node(total: pd.Series, nodes: pd.Series) -> pd.Series:
    return fmt_num(num(total) / num(nodes))


def normalize(df: pd.DataFrame, source: str, trace: str) -> pd.DataFrame:
    df = df.copy()
    is_acme, is_mlperf = source == "acme_trace", source == "mlperf"

    if is_acme:
        df = df.rename(columns=ACME_RENAMES)
        for c in ("submit_time", "start_time", "end_time", "fail_time", "stop_time"):
            if c in df:
                df[c] = fmt_ts(df[c])
        df["model_name"] = df["method"] = df["tokens_per_sample"] = df["batch_size"] = ""
    elif is_mlperf:
        df = df.rename(columns=MLPERF_RENAMES)
        for c in ("start_time", "end_time"):
            df[c] = fmt_ts(df[c], epoch_ms=True)
        df["state"] = df["state"].map(lambda v: STATE_MAP.get(v, v))
        df["model_name"], df["method"], df["tokens_per_sample"] = "llama2-70b", "lora", "8192"
        df["batch_size"] = ""
        df["job_id"] = df["company"] + "/" + df["system_name"] + "/" + df["log_file"]
    else:
        df = df.rename(columns=POWER_RENAMES)
        df = df.replace("Not reported", "")
        df["model_name"] = map_model(df["model_name"])
        df["method"] = df["method"].str.lower()
        df["number_nodes"] = "1"
        df["job_id"] = df["run_id"]

    df["gpu_model"] = map_gpu(df["gpu_model"])

    if "_total_gpus" in df:
        df["total_gpus"] = fmt_num(df["_total_gpus"])
        df["number_gpus"] = per_node(df.pop("_total_gpus"), df["number_nodes"])
    for c in ("number_nodes", "train_runtime", "queue_time", "tokens_per_sample", "batch_size"):
        if c in df:
            df[c] = fmt_num(df[c])

    if "state" in df:
        bad = set(df["state"].unique()) - VALID_STATES
        assert not bad, f"unknown states {bad}"
    ok = num(df["train_runtime"]).notna()
    if "state" in df:
        ok &= df["state"] == "COMPLETED"
    if source == "power_trace":
        # The power trace has no run status. Runs that stop well short of the
        # 30/120-min time box while drawing idle power (<115 W per GPU; H100/H200
        # idle is ~70-110 W) did no training, e.g. 70B+ full fine-tunes on 4 GPUs.
        w_gpu = num(df["mean_total_power_w"]) / num(df["number_gpus"])
        ok &= ~((num(df["train_runtime"]) < IDLE_MAX_RUNTIME_S) & (w_gpu < IDLE_MAX_W_PER_GPU))
    df["is_valid"] = ok

    df["source"], df["trace"] = source, trace
    lead = KAVIER_COLS + META_COLS
    rest = [c for c in df.columns if c not in lead]
    return df[lead + rest]


def main() -> None:
    results = []
    for path in sorted(PARSED.glob("*/*.csv")):
        source = path.parent.name
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        out = normalize(raw, source, path.stem)
        dest = OUT / source / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(dest, index=False)
        results.append((path, raw, out))
        print(f"{dest.relative_to(HERE)}: {len(out)} rows, {len(out.columns)} cols")

    check(results)
    print("gpu_model not in Kavier library (kept as-is):", sorted(unmapped_gpus))
    print("model_name not in Kavier library (kept as HF id):", sorted(unmapped_models))


def check(results) -> None:
    from kavier.sdk.library.gpu import GPU_SPEC_LIBRARY  # type: ignore
    from kavier.sdk.library.llm import LLM_SPEC_LIBRARY  # type: ignore
    from kavier.sdk.training.core.engine import normalise_method  # type: ignore

    for v in GPU_MAP.values():
        assert v in GPU_SPEC_LIBRARY, f"GPU_MAP target {v!r} not in Kavier"
    for v in MODEL_MAP.values():
        assert v in LLM_SPEC_LIBRARY, f"MODEL_MAP target {v!r} not in Kavier"

    for path, raw, out in results:
        assert len(raw) == len(out), f"{path.name}: row count changed"
        renamed = {**ACME_RENAMES, **MLPERF_RENAMES, **POWER_RENAMES}
        for c in raw.columns:
            assert c in out.columns or renamed.get(c) in out.columns or (
                renamed.get(c) == "_total_gpus" and "total_gpus" in out.columns
            ), f"{path.name}: column {c} lost"
        for m in set(out["method"]) - {""}:
            normalise_method(m)
    print("checks passed: row counts, no lost columns, Kavier names/methods valid")


if __name__ == "__main__":
    sys.exit(main())
