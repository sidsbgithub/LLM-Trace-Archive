#!/usr/bin/env python3
"""Parse the Swiss AI / DataSys serving trace: all (trace.jsonl, 16.3 M requests) and qwen3-32b-buckets-sample.

trace.jsonl (7 GB) is read in blocks by several processes. The licence is unclear: do not redistribute the output.
"""
import math
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import orjson
import pyarrow as pa

from common import add_models, main, raw_file, read_jsonl, upsert, utc, write_trace

SOURCE = {
    "source_id": "swissai", "name": "Swiss AI / DataSys LLM serving trace (ETH Zurich)",
    "paper": "OpenTela: Unifying Decentralized Computing Resources for Heterogeneous LLM Serving", "venue": "OSDI 2026",
    "link": "https://www.usenix.org/conference/osdi26/presentation/yao",
    "repository": "https://huggingface.co/datasets/eth-easl/swissai-serving-trace",
    "license": "unclear ('other', no terms given): do not redistribute",
}
# GPUs of the three clusters (OpenTela paper, section 6). The trace does not say which request ran on which, so gpu_id is null.
# The fields are the arguments of Kavier's GPUSpec; null: not published (Kavier has defaults for mfu_factor and the powers
# below max, but needs a base_power_w).
GPUS = [
    {"gpu_id": "A100-SXM4-80GB", "name": "NVIDIA A100 80GB (SXM4)", "memory_gb": 80, "memory_bandwidth_gbps": 2039,
     "fp_16_tensor_core_tflops": 312, "gpu_cores": 6912, "gpu_core_max_mhz": 1410, "base_power_w": 400, "mfu_factor": 0.4513,
     "network_bandwidth_gbps": 4800, "idle_power_w": 75, "max_power_w": 400, "mse_calib_factor": 1.0,
     "spec_source": "Kavier library, NVIDIA-A100-SXM4-80GB",
     "note": "Bristen cluster. The paper only says A100; CSCS documents 80 GB nodes and a variant with 96 GB."},
    {"gpu_id": "GH200-96GB", "name": "NVIDIA GH200 Grace Hopper (96 GB HBM3)", "memory_gb": 96, "memory_bandwidth_gbps": 4000,
     "fp_16_tensor_core_tflops": 990, "gpu_cores": 16896, "gpu_core_max_mhz": 1980, "base_power_w": None, "mfu_factor": None,
     "network_bandwidth_gbps": None, "idle_power_w": None, "max_power_w": None, "mse_calib_factor": None,
     "spec_source": "NVIDIA GH200 datasheet; cores = 132 SMs x 128, clock derived from 67 TFLOPS FP32",
     "note": "Clariden and Breithorn clusters. The power is configurable, 450 to 1000 W for CPU and GPU together, so "
             "base_power_w has to be chosen for a simulation."},
]
STATUS = {"DEFAULT": "ok", "ERROR": "error"}
FIELDS = ["created_at", "finished_at", "model", "status", "reported_token_input", "reported_token_output"]
BLOCK = 128 << 20
ISSUES = [
    "Licence unclear: do not redistribute this trace.",
    "max_tokens is what the client sent; values that are not a positive number ('null', 'inf', lists) are null.",
]


def max_tokens(rec):
    """Output limit as a number, NaN if the client sent none or something unusable."""
    value = (rec.get("model_parameters") or {}).get("max_tokens")
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return math.nan
    try:
        value = float(value)
    except ValueError:
        return math.nan
    return value if 0 < value < 2**53 and value.is_integer() else math.nan


def model_name(name):
    """Model name as logged; None for the null marker and for API keys that a client sent as the model name."""
    return None if name == "\\N" or name.startswith("sk-") else name


def times(values):
    """'2025-08-21T14:34:25.590Z' or '2025-03-01 10:00:00.123' (also UTC: the latencies show no offset) or '\\N' (missing)."""
    return np.array(["NaT" if v == "\\N" else v.removesuffix("Z") for v in values], dtype="datetime64[ms]")


def to_columns(recs):
    """Records -> arrays; model and status stay as codes with their names."""
    models, statuses = {}, {}
    created, finished = times([r["created_at"] for r in recs]), times([r["finished_at"] for r in recs])
    col = {
        "time": created.astype(np.int64),
        "latency_s": np.where(np.isnat(finished), np.nan, (finished - created).astype(np.int64) / 1000),
        "num_input_tokens": np.array([r["reported_token_input"] for r in recs], dtype=float),
        "num_output_tokens": np.array([r["reported_token_output"] for r in recs], dtype=float),
        "max_tokens": np.array([max_tokens(r) for r in recs]),
        "model": np.array([-1 if m is None else models.setdefault(m, len(models)) for m in (model_name(r["model"]) for r in recs)],
                          dtype=np.int32),  # -1: no model
        "status": np.array([statuses.setdefault(r["status"], len(statuses)) for r in recs], dtype=np.int32),
    }
    for c in ("num_input_tokens", "num_output_tokens"):
        col[c][col[c] == -1] = np.nan  # -1: unavailable
    return col, list(models), list(statuses)


def parse_block(path, start, end):
    """The lines that begin in bytes [start, end) -> (columns, models, statuses)."""
    with open(path, "rb") as f:
        if start:
            f.seek(start - 1)
            f.readline()  # the line that begins in the previous block
        recs = []
        while f.tell() < end:
            line = f.readline()
            if line.strip():
                recs.append(orjson.loads(line))
    if any(k not in r for r in recs for k in FIELDS):
        raise ValueError(f"record without one of {FIELDS}")
    return to_columns(recs)


def write(trace, blocks, *, extra=None, **kwargs):
    """Join the blocks, give model and status common codes, and write the trace."""
    model_index, status_index = {}, {}
    for col, models, statuses in blocks:
        col["model"] = np.array([model_index.setdefault(m, len(model_index)) for m in models] + [-1])[col["model"]]
        col["status"] = np.array([status_index.setdefault(s, len(status_index)) for s in statuses])[col["status"]]
    col = {k: np.concatenate([b[0][k] for b in blocks]) for k in blocks[0][0]}
    blocks.clear()
    mapping = {s: STATUS.get(s, "unknown") for s in sorted(status_index)}
    unified = sorted(set(mapping.values()))
    add_models({m: m for m in model_index})
    columns = {
        "num_input_tokens": col["num_input_tokens"], "num_output_tokens": col["num_output_tokens"],
        "arrival_s": (col["time"] - col["time"].min()) / 1000,
        "status": pa.DictionaryArray.from_arrays(np.array([unified.index(mapping[s]) for s in status_index])[col["status"]], unified),
        "latency_s": col["latency_s"], "max_tokens": col["max_tokens"], **(extra or {}),
    }
    no_model = col["model"] < 0
    single = next(iter(model_index)) if len(model_index) == 1 and not no_model.any() else None
    if single is None:
        columns["model_id"] = pa.DictionaryArray.from_arrays(pa.array(col["model"], mask=no_model), list(model_index))
        kwargs["known_issues"] = [*kwargs["known_issues"], f"{no_model.sum():,} requests have no model: the raw value is a null "
                                  "marker, or looks like an API key sent by mistake and was removed."]
    no_tokens = np.isnan(col["num_input_tokens"]) | np.isnan(col["num_output_tokens"])
    if no_tokens.any():
        failed = np.array([mapping[s] == "error" for s in status_index])[col["status"]]
        kwargs["known_issues"] = [
            *kwargs["known_issues"],
            f"{no_tokens.sum():,} requests miss the input or output token count ({(no_tokens & failed).sum():,} failed ones and "
            f"{(no_tokens & ~failed).sum():,} with status ok); they are kept because they have a status. Remove them before a "
            "simulation.",
            f"latency_s is finished_at - created_at. It is null for {np.isnan(col['latency_s']).sum():,} requests without an end "
            f"time, and {(col['latency_s'] > 3600).sum():,} requests last more than an hour (maximum "
            f"{np.nanmax(col['latency_s']) / 86400:.0f} days)."]
    write_trace("swissai", trace, columns, rows_read=len(no_tokens), start_time_utc=utc(np.datetime64(int(col["time"].min()), "ms")),
                model_id=single, status_mapping=mapping, **kwargs)


def parse_all(trace):
    path = raw_file("swissai", "trace.jsonl")
    upsert("gpus.json", "gpu_id", GPUS)
    size = path.stat().st_size
    starts = range(0, size, BLOCK)
    with ProcessPoolExecutor(min(8, os.cpu_count())) as pool:
        blocks = list(pool.map(parse_block, [path] * len(starts), starts, [min(s + BLOCK, size) for s in starts]))
    write(trace, blocks,
          description="All requests to the LLM serving platform of the Swiss AI research cluster, July 2024 to October 2025, for "
                      "many models (see model_id). The GPU is not recorded per request; the OpenTela paper describes clusters with "
                      "A100 and GH200 GPUs (gpus.json).",
          known_issues=[*ISSUES, "Model names are kept as logged, including typos such as 'Qwen/Qwen3-32Bb' (those requests fail)."])


def parse_sample(trace):
    recs, read, _ = read_jsonl(raw_file("swissai", "qwen3-32b-buckets.sample.jsonl"), [*FIELDS, "bucket_ids", "token_count"])
    if len(recs) != read or {len(r["bucket_ids"]) - -(-r["token_count"] // 16) for r in recs} != {0}:
        raise ValueError("unexpected record in the bucket sample")
    write(trace, [to_columns(recs)], extra={"hashed_input": [r["bucket_ids"] for r in recs]}, tokens_per_hash_block=16,
          description="The first 1 MB of qwen3-32b-buckets.jsonl (4.62 GB, 3,994,435 requests): requests to Qwen/Qwen3-32B with "
                      "hashes of their input tokens.",
          known_issues=[*ISSUES,
                        "Not a random sample: it is the start of a file that is not ordered by time, so the arrival pattern is not "
                        "representative.",
                        "The same requests are also in swissai/all, without hashes: do not add the two traces together.",
                        "hashed_input: 16-token blocks with right padding. They cover the source's token_count, which is slightly "
                        "lower than num_input_tokens (the count reported by the server)."])


if __name__ == "__main__":
    main(SOURCE, {"all": parse_all, "qwen3-32b-buckets-sample": parse_sample}, __doc__)
