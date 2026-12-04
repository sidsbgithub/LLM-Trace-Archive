#!/usr/bin/env python3
"""Run every trace in Kavier with the models and GPUs of its paper's experiments -> kavier_results/paper_setups/

    git submodule update --init                           # once: Kavier is in external/kavier
    python3 to_kavier.py                                  # once: builds kavier_data/
    python3 run_paper_setups.py                           # every trace
    python3 run_paper_setups.py mooncake qwen-bailian/to-c   # only some sources or traces; the other results are kept

No trace says which GPU served a request, and only Swiss AI says which model. So SETUPS below lists what the papers used in their own
experiments, and where they say so. If a paper used several models or GPUs, the trace is run with each of them. Swiss AI requests are
run with the model that served them.

Output:
  requests/<trace>/<model>_<gpu>.parquet   one row per request: request_index (as in parsed_data/), prefill_s, decode_s and, if the trace
                                           has block hashes, cache_hit. Not in git: large, and Swiss AI must not be redistributed
  summary.csv, report.md                   one row per run

Traces with block hashes use Kavier's prefix cache, shared by all requests: a hit on the first 1,024 tokens skips the whole prefill.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAVIER = ROOT.parent.parent / "external" / "kavier" / "src"
if not KAVIER.exists():
    sys.exit("external/kavier is empty. Run: git submodule update --init")
sys.path[:0] = [str(KAVIER), str(ROOT / "analysis_scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from common import DATA_DIR, Report, num, pct, seconds  # noqa: E402
from kavier.sdk.inference.core.cache import PrefixCache  # noqa: E402
from kavier.sdk.inference.core.config import CacheAction, CacheCfg, CacheScope, SimConfig  # noqa: E402
from kavier.sdk.inference.core.metrics import Metrics  # noqa: E402
from kavier.sdk.inference.core.runner import TASK_ORIGIN_MS, RequestInput, run_request_loop  # noqa: E402
from kavier.sdk.inference.stages.prefill import get_prefill_time_s  # noqa: E402
from kavier.sdk.library import get_gpu, get_llm  # noqa: E402
from kavier.sdk.library.specs import GPUSpec, LLMSpec  # noqa: E402

IN_DIR = ROOT / "kavier_data"
OUT_DIR = ROOT / "kavier_results"
TOPIC = "paper_setups"
MIN_PREFIX = 1024  # Kavier's default; it compares only this many tokens, so the rest of a prompt is not loaded
MAX_PROMPTS = 10_000  # prompts in the prefix cache, the default of Kavier's CacheCfg (its command line uses 10: almost no hits)
ROWS, ROWS_WITH_TOKENS = 500_000, 5_000  # per batch

AS_SERVED = "as served"  # the model_id of each request, with the architecture from metadata/models.json

# Models and GPUs that Kavier's library does not have. Only m_params, active_params and p_bytes change the simulated times, and for a
# GPU the TFLOPS and the bandwidth. Models: Hugging Face config.json and parameter counts.
MODELS = {
    "qwen2-7b": dict(n_layers=28, n_heads=28, d_head=128, d_model=3584, p_bytes=2, m_params=7.616e9),
    "qwen2.5-14b": dict(n_layers=48, n_heads=40, d_head=128, d_model=5120, p_bytes=2, m_params=14.77e9),
    "qwen2.5-72b": dict(n_layers=80, n_heads=64, d_head=128, d_model=8192, p_bytes=2, m_params=72.71e9),
    "internlm2.5-20b": dict(n_layers=48, n_heads=48, d_head=128, d_model=6144, p_bytes=2, m_params=19.86e9),
    "qwen3-235b-a22b-fp8": dict(n_layers=94, n_heads=64, d_head=128, d_model=4096, p_bytes=1, m_params=235.1e9, active_params=22e9),
}
A100, H100, H200, A800, H20, GH200 = "A100-SXM4-80GB", "H100-SXM", "H200-SXM", "A800-SXM4-80GB", "H20-96GB", "GH200-96GB"
IN_KAVIER = {A100: "NVIDIA-A100-SXM4-80GB", H100: "H100-SXM", H200: "H200 SXM"}

# (model in the paper, model in Kavier, GPU, number of GPUs the paper runs the model on, section of the paper)
SPLITWISE = [("Llama2-70B", "llama2-70b", A100, 8, "III"), ("Llama2-70B", "llama2-70b", H100, 8, "III"),
             ("BLOOM-176B", "BLOOM-176B", A100, 8, "III"), ("BLOOM-176B", "BLOOM-176B", H100, 8, "III")]
QWEN = [("Qwen2-7B", "qwen2-7b", A800, 1, "4.3"), ("Llama2-13B", "Llama-2-13B", A800, 1, "4.3"), ("Llama3-70B", "llama3-70b", A800, 4, "4.3")]
ACDC = [("Qwen3-30B-A3B", "qwen3-30b-a3b", H20, 8, "4.4"), ("Qwen3-32B", "qwen3-32b", H20, 8, "4.4"),
        ("Qwen3-32B", "qwen3-32b", H100, 8, "4.4")]
SETUPS = {  # source or trace; a trace goes before its source
    "azure-2023": SPLITWISE,
    "azure-2025": [("Llama3.2-11B (language part: Llama 3.1 8B)", "llama3.1-8b", A100, 4, "5.1, Table 1"),
                   ("InternVL-2.5 26B (language part: InternLM 20B)", "internlm2.5-20b", A100, 8, "5.1, Table 1")],
    "ghcp-2026": [("Qwen3-32B", "qwen3-32b", A100, 4, "9.2, C.2"), ("Qwen3-235B-A22B (FP8)", "qwen3-235b-a22b-fp8", A100, 8, "9.2, C.2"),
                  ("Qwen3-235B-A22B (precision not stated, FP8 assumed)", "qwen3-235b-a22b-fp8", H200, 8, "9.3, C.3 (simulator)")],
    "mooncake": [("dummy LLaMA3-70B", "llama3-70b", A800, 8, "5, 5.1")],
    "qwen-bailian": QWEN,
    "servegen/conversations": [("Qwen2.5-14B", "qwen2.5-14b", A100, 2, "6.3"),
                               ("Qwen2.5-72B", "qwen2.5-72b", H20, 4, "6.4")],
    "servegen": ACDC,
    "swissai/qwen3-32b-buckets-sample": [("Qwen3-32B", "qwen3-32b", GH200, None, "6, cluster setup"),
                                         ("Qwen3-32B", "qwen3-32b", A100, None, "6, cluster setup")],
    "swissai": [("the model of each request", AS_SERVED, GH200, None, "6, cluster setup"),
                ("the model of each request", AS_SERVED, A100, None, "6, cluster setup")],
}


def gpu_spec(name):
    if name in IN_KAVIER:
        return get_gpu(IN_KAVIER[name])
    if name == A800:  # an A100 with a slower NVLink (400 instead of 600 GB/s), which Kavier's inference does not use
        gpu = copy.copy(get_gpu(IN_KAVIER[A100]))
        gpu.name, gpu.network_bandwidth_gbps = name, 3200.0
        return gpu
    if name == H20:  # 148 TFLOPS in FP16, 4.0 TB/s, 400 W
        known = {"memory_gb": 96, "memory_bandwidth_gbps": 4000, "fp_16_tensor_core_tflops": 148, "base_power_w": 400}
    else:
        gpus = {g["gpu_id"]: g for g in json.loads((DATA_DIR / "metadata" / "gpus.json").read_text())}
        known = {k: gpus[name][k] for k in ("memory_gb", "memory_bandwidth_gbps", "fp_16_tensor_core_tflops")} | {"base_power_w": 0}
    # cores, clock and power only matter for energy and OpenDC files, which this script does not make
    return GPUSpec(gpu_name=name, gpu_cores=0, gpu_core_max_mhz=0, **known)


def llm_specs(name):
    """Kavier model of every model_id, or {None: model} if one model runs the whole trace."""
    if name != AS_SERVED:
        return {None: LLMSpec(llm_name=name, **MODELS[name]) if name in MODELS else get_llm(name)}
    fields = ("n_layers", "n_heads", "d_head", "d_model", "p_bytes", "m_params", "active_params")
    models = json.loads((DATA_DIR / "metadata" / "models.json").read_text())
    return {m["model_id"]: LLMSpec(llm_name=m["model_id"], **{f: m[f] for f in fields}) for m in models if m["m_params"]}


def request_ids(trace, with_model):
    """request_index and model_id of the rows of kavier_data/: the requests that have both token counts, in the same order."""
    counts = ["num_input_tokens", "num_output_tokens"]
    table = pq.read_table(DATA_DIR / trace["file"], columns=["request_index", *counts, *(["model_id"] if with_model else [])],
                          read_dictionary=["model_id"] if with_model else None)
    return table.filter(pc.and_(table[counts[0]].is_valid(), table[counts[1]].is_valid()))


def simulate(requests, llm, gpu, cache, cfg):
    """Prefill and decode seconds of the requests, from Kavier's own loop."""
    loop = run_request_loop(requests, llm=llm, gpu=gpu, cache=cache, cfg=cfg, metrics=Metrics(), t0_ms=TASK_ORIGIN_MS)
    return np.array([(prefill, decode) for _, _, _, prefill, decode in loop]).reshape(-1, 2)


def run(trace, setup):
    paper_model, model, gpu_name, gpus_in_paper, section = setup
    name, start = trace["trace_id"], time.time()
    file = pq.ParquetFile(IN_DIR / trace["file"])
    cached = "input_tokens" in file.schema_arrow.names
    gpu, llms = gpu_spec(gpu_name), llm_specs(model)
    ids = request_ids(trace, model == AS_SERVED)
    if len(ids) != file.metadata.num_rows:
        sys.exit(f"{name}: kavier_data/ does not match parsed_data/. Run to_kavier.py again.")
    cfg = SimConfig(export_rate=1e9,  # one snapshot of the GPU usage per request: they are not used here
                    cache=CacheCfg(MIN_PREFIX, CacheAction.PREFILL if cached else CacheAction.NONE, CacheScope.GLOBAL, MAX_PROMPTS))
    cache = PrefixCache(cfg.cache)

    path = OUT_DIR / TOPIC / "requests" / name / f"{model.replace(' ', '-')}_{gpu_name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("request_index", pa.int64()), ("prefill_s", pa.float32()), ("decode_s", pa.float32())]
                       + ([("cache_hit", pa.bool_())] if cached else []))
    tmp, offset, skipped, no_cache_s, results = path.with_suffix(".tmp"), 0, 0, 0.0, []
    with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for batch in file.iter_batches(ROWS_WITH_TOKENS if cached else ROWS,
                                       columns=["num_input_tokens", "num_output_tokens", *(["input_tokens"] if cached else [])]):
            n_in, n_out = batch["num_input_tokens"].to_numpy(), batch["num_output_tokens"].to_numpy()
            tokens = pc.list_slice(batch["input_tokens"], 0, MIN_PREFIX).to_pylist() if cached else None
            part = ids.slice(offset, len(batch))
            offset += len(batch)
            times = np.full((len(batch), 2), np.nan)  # stays empty for models without a known architecture
            if model == AS_SERVED:
                model_ids = part["model_id"].to_pandas()
                groups = model_ids.groupby(model_ids, observed=True).indices
            else:
                groups = {None: slice(None)}
            for model_id, rows in groups.items():
                if model_id not in llms:
                    continue
                llm, i, o = llms[model_id], n_in[rows], n_out[rows]
                prompts = tokens if cached else [None] * len(i)
                times[rows] = simulate((RequestInput(None, *r) for r in zip(i.tolist(), o.tolist(), prompts)), llm, gpu, cache, cfg)
                no_cache_s += get_prefill_time_s(i, llm, gpu).sum()
            done = ~np.isnan(times[:, 0])
            skipped += (~done).sum()
            times = times[done]
            columns = [part["request_index"].to_numpy()[done], times[:, 0].astype("float32"), times[:, 1].astype("float32")]
            if cached:
                columns.append(times[:, 0] == 0)  # only a hit has no prefill: any other one takes at least Kavier's 25 ms
            writer.write_table(pa.table([pa.array(c) for c in columns], schema=schema))
            results.append(times)
    tmp.replace(path)

    prefill, decode = np.concatenate(results).T
    latency = prefill + decode
    llm = llms.get(None)
    weights = llm.m_params * llm.p_bytes / 1e9 if llm else np.nan
    row = {"trace": name, "paper_model": paper_model, "kavier_model": model, "gpu": gpu_name, "gpus_in_paper": gpus_in_paper,
           "paper_section": section, "weights_gb": weights, "gpu_memory_gb": gpu.memory_gb, "requests": len(latency), "skipped": skipped,
           "cache_hit_ratio": cache.hits / len(latency) if cached else np.nan, "prefill_median_s": np.median(prefill[prefill > 0]),
           "decode_median_s": np.median(decode), "latency_median_s": np.median(latency), "latency_p99_s": np.percentile(latency, 99),
           "prefill_gpu_hours": prefill.sum() / 3600, "prefill_gpu_hours_without_cache": no_cache_s / 3600,
           "decode_gpu_hours": decode.sum() / 3600}
    print(f"  {model} on {gpu_name}: {len(latency):,} requests in {time.time() - start:.0f} s"
          + (f", {skipped:,} skipped (unknown model)" if skipped else ""))
    return row


def hours(x):
    return num(x, 0 if x >= 1000 else 1)


def write_report(summary):
    report = Report(TOPIC, "Every trace with the models and GPUs of its paper", f"""
Each trace simulated with Kavier, once for every model and GPU that the experiments of its paper use. Section: where the paper says so.

**How to read it**

- Kavier runs one request at a time on **one** GPU: no batching, no queueing, no splitting of a model over GPUs and no check of the
  memory. The papers use 1 to 8 GPUs per model (column GPUs in paper), so the times are not a prediction of their results.
- GPU hours: time to run all requests one after the other.
- Traces with block hashes use Kavier's prefix cache ({MAX_PROMPTS:,} prompts, shared by all requests). A hit compares the first
  {MIN_PREFIX:,} tokens and skips the whole prefill, also the part that is new, so the saving is an upper estimate for these prefixes.
  The other traces run without a cache. For Copilot that overstates the prefill a lot, as most of its prompt tokens were cached.
- `azure-2025`: Kavier only has the language part of the models, not the image encoder. Llama 3.2 reads image tokens with cross-attention,
  but Kavier treats them like text, so its prefill is too long.
- `swissai`: the GPU of a request is not known. The platform has GH200 (production) and A100 (smaller workloads) nodes, so the trace is run
  once on each. `swissai/all` uses the model of each request; requests to models without a known architecture are skipped.
- A800, H20, GH200 and some models are not in Kavier's library. Their data is in `run_paper_setups.py` and `metadata/gpus.json`.
""", out_dir=OUT_DIR)
    report.table(summary, "summary", "All runs", {
        "trace": ("Trace", None), "paper_model": ("Model in paper", None), "gpu": ("GPU", None),
        "gpus_in_paper": ("GPUs in paper", num), "paper_section": ("Section", None), "requests": ("Requests", num),
        "cache_hit_ratio": ("Cache hits", pct), "prefill_median_s": ("Median prefill without a hit (s)", seconds),
        "decode_median_s": ("Median decode (s)", seconds), "latency_median_s": ("Median latency (s)", seconds),
        "latency_p99_s": ("p99 latency (s)", seconds), "prefill_gpu_hours": ("GPU hours, prefill", hours),
        "prefill_gpu_hours_without_cache": ("without cache", hours),
        "decode_gpu_hours": ("GPU hours, decode", hours)})
    report.text("Times of every request: `requests/<trace>/<model>_<gpu>.parquet`, not in git. Run the script to build them.")
    report.write()


def main():
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="source[/trace]", help="what to run (default: every trace)")
    args = parser.parse_args()
    traces = [t for t in json.loads((DATA_DIR / "metadata" / "traces.json").read_text()) if t["file"]]
    unknown = set(args.names) - {t["trace_id"] for t in traces} - {t["source_id"] for t in traces}
    if unknown:
        parser.error(f"unknown or empty: {', '.join(sorted(unknown))}; choose from {', '.join(t['trace_id'] for t in traces)}")

    rows, missing = [], []
    for trace in traces:
        name = trace["trace_id"]
        if args.names and not {name, trace["source_id"]} & set(args.names):
            continue
        if not ((IN_DIR / trace["file"]).exists() and (DATA_DIR / trace["file"]).exists()):
            missing.append(name)
            continue
        print(f"{name}:")
        rows += [run(trace, setup) for setup in SETUPS.get(name) or SETUPS[trace["source_id"]]]
    if rows:
        summary, old = pd.DataFrame(rows), OUT_DIR / TOPIC / "summary.csv"
        if old.exists():  # keep the results of the traces that were not run now
            before = pd.read_csv(old)
            summary = pd.concat([before[~before["trace"].isin(summary["trace"])], summary])[list(summary.columns)]
        order = {t["trace_id"]: i for i, t in enumerate(traces)}
        write_report(summary.sort_values("trace", key=lambda s: s.map(order), kind="stable"))
    if missing:
        sys.exit(f"not run, no file in kavier_data/ or parsed_data/: {', '.join(missing)}. Run the download and parser scripts and to_kavier.py.")


if __name__ == "__main__":
    main()
