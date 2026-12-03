#!/usr/bin/env python3
"""Operational scenario: A100 or H100 for the prefill and for the decode of Llama 2 70B? -> kavier_results/splitwise/

    git submodule update --init                           # once: Kavier is in external/kavier
    python3 splitwise_scenario.py

We have to serve the requests of the Splitwise traces (azure-2023/code and azure-2023/conv) with Llama 2 70B and can rent A100 and
H100 GPUs. Splitwise (ISCA'24) runs the two phases of a request on different machines, so the GPU can be chosen per phase:

  prefill   reads the prompt and gives the first token; limited by the compute of the GPU
  decode    writes the other tokens one by one; limited by the memory bandwidth

Kavier simulates every request of a trace on each GPU and gives its prefill and its decode time. From these follow, per phase:

  time      GPU time of all requests
  energy    time x Kavier's power model at its utilisation of a busy GPU (95 %)
  cost      time x price of the GPU

The best GPU of a phase wins at least two of the three. Then the four ways to combine the GPUs are compared on whole requests. A
request that changes the GPU also waits for its KV cache to be copied. At last, the same choice is made with the speeds that the
paper measured on real machines instead of Kavier's, to see which conclusions do not depend on the simulator.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAVIER = ROOT.parent.parent / "external" / "kavier" / "src"
if not KAVIER.exists():
    sys.exit("external/kavier is empty. Run: git submodule update --init")
sys.path[:0] = [str(KAVIER), str(ROOT / "analysis_scripts")]

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import AQUA, BLUE, INK, NEUTRAL, ORANGE, Report, load, num, traces  # noqa: E402
from kavier.sdk.energy.engine import mse_power  # noqa: E402
from kavier.sdk.inference.core.cache import PrefixCache  # noqa: E402
from kavier.sdk.inference.core.config import CacheAction, CacheCfg, SimConfig  # noqa: E402
from kavier.sdk.inference.core.metrics import Metrics  # noqa: E402
from kavier.sdk.inference.core.runner import TASK_ORIGIN_MS, RequestInput, run_request_loop  # noqa: E402
from kavier.sdk.io.constants import MAX_GPU_UTILIZATION  # noqa: E402
from kavier.sdk.library import get_gpu, get_llm  # noqa: E402

OUT_DIR = ROOT / "kavier_results"
LLM = "llama2-70b"
GPUS = {"A100": "NVIDIA-A100-SXM4-80GB", "H100": "H100-SXM"}  # name in Kavier; the SXM versions, as in the paper
PRICE = {"A100": 17.6 / 8, "H100": 38.0 / 8}  # $ per GPU and hour: Splitwise, Table I, machines with 8 GPUs
PHASES, METRICS = ("prefill", "decode"), ("time", "energy", "cost")
CONFIGS = {"A100 only": ("A100", "A100"), "H100 only": ("H100", "H100"),  # (prefill, decode)
           "H100 prefill, A100 decode": ("H100", "A100"), "A100 prefill, H100 decode": ("A100", "H100")}

# KV cache of one token: key and value x layers x KV heads x head size x 2 bytes. Kavier does not know the KV heads (Llama 2 70B: 8).
KV_HEADS = 8
LINK_BYTES_PER_S = 25e9  # Splitwise, section II: 25 to 50 GB/s between two GPUs

# Splitwise, Table IV: median latency in ms on (A100, H100) machines, Llama 70B, one request at a time
MEASURED = {"azure-2023/code": {"prefill": (185, 95), "decode": (52, 31)},
            "azure-2023/conv": {"prefill": (155, 84), "decode": (40, 28)}}


def simulate(df, gpu):
    """Run the requests through Kavier -> prefill and decode seconds of each request."""
    cfg = SimConfig(export_rate=1e9, cache=CacheCfg(action=CacheAction.NONE))  # no snapshots of the GPU usage: not used here
    requests = (RequestInput(None, i, o, None) for i, o in zip(df["num_input_tokens"].tolist(), df["num_output_tokens"].tolist()))
    loop = run_request_loop(requests, llm=get_llm(LLM), gpu=get_gpu(GPUS[gpu]), cache=PrefixCache(cfg.cache), cfg=cfg, metrics=Metrics(),
                            t0_ms=TASK_ORIGIN_MS)
    times = np.array([(prefill, decode) for _, _, _, prefill, decode in loop])
    return {"prefill": times[:, 0], "decode": times[:, 1]}


def watt(gpu):
    return mse_power(MAX_GPU_UTILIZATION, 0.0, get_gpu(GPUS[gpu]))


def price_of(metric, gpu):
    """What one GPU second costs in each metric: seconds, Wh, $."""
    return {"time": 1.0, "energy": watt(gpu) / 3600, "cost": PRICE[gpu] / 3600}[metric]


def phase_row(name, phase, df, times):
    tokens = df["num_input_tokens" if phase == "prefill" else "num_output_tokens"].sum()
    row = {"trace": name, "phase": phase}
    for metric in METRICS:
        a, h = (times[g][phase].sum() * price_of(metric, g) for g in GPUS)
        scale = 1000 / tokens if metric == "time" else 1e6 / tokens  # ms per token, Wh and $ per million tokens
        row |= {f"{metric}_a100": a * scale, f"{metric}_h100": h * scale, f"{metric}_h100_vs_a100": h / a}
    return row | choose({m: row[f"{m}_h100_vs_a100"] for m in METRICS})


def choose(ratios):
    """Winner of every metric from H100 / A100 ratios, and the GPU that wins at least two of the three."""
    won = {f"{m}_best": "H100" if r < 1 else "A100" for m, r in ratios.items()}
    return won | {"best": max(GPUS, key=list(won.values()).count)}


def config_row(name, config, df, times):
    prefill_gpu, decode_gpu = CONFIGS[config]
    prefill, decode = times[prefill_gpu]["prefill"], times[decode_gpu]["decode"]
    llm = get_llm(LLM)
    kv_bytes = 2 * llm.n_layers * KV_HEADS * llm.d_head * llm.p_bytes * df["num_input_tokens"].to_numpy()
    copy = kv_bytes / LINK_BYTES_PER_S if prefill_gpu != decode_gpu else np.zeros(len(df))
    total = prefill + copy + decode
    hours = df["arrival_s"].max() / 3600
    spent = {m: (prefill.sum() * price_of(m, prefill_gpu) + decode.sum() * price_of(m, decode_gpu)) / len(df) * 1000 for m in METRICS}
    return {"trace": name, "config": config, "ttft_median_s": np.median(prefill), "latency_median_s": np.median(total),
            "latency_p99_s": np.percentile(total, 99), "kv_copy_median_ms": np.median(copy) * 1000, "wh_per_1000_requests": spent["energy"],
            "usd_per_1000_requests": spent["cost"], "prefill_gpus_busy": prefill.sum() / 3600 / hours,
            "decode_gpus_busy": decode.sum() / 3600 / hours}


def measured_row(name, phase, kavier):
    a, h = MEASURED[name][phase]
    ratios = {m: h / a * price_of(m, "H100") / price_of(m, "A100") for m in METRICS}
    return {"trace": name, "phase": phase, "measured_ms_a100": a, "measured_ms_h100": h, **{f"{m}_h100_vs_a100": r for m, r in ratios.items()},
            **choose(ratios), "best_kavier": kavier["best"]}


def phase_chart(phases, measured):
    """H100 / A100 per phase and metric: simulated and with the measured speeds."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5), sharey=True)
    for ax, phase in zip(axes, PHASES):
        for y, metric in enumerate(reversed(METRICS)):
            for df, color, offset, label in ((phases, BLUE, 0.12, "simulated with Kavier"),
                                             (measured, ORANGE, -0.12, "with the speeds measured in the paper")):
                values = df[df["phase"] == phase].set_index("trace")[f"{metric}_h100_vs_a100"]
                ax.hlines(y + offset, values.min(), values.max(), color=color, alpha=0.45, linewidth=3)
                ax.plot(values, [y + offset] * len(values), "o", color=color, markersize=8, markeredgecolor="white", label=label if y == 0 else None)
                ax.text(values.max() + 0.05, y + offset, " / ".join(dict.fromkeys(f"{v:.2f}" for v in values)), va="center", fontsize=8,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.axvline(1, color=INK, linewidth=1, zorder=1)
        ax.text(0.98, 2.62, "H100 is better", ha="right", fontsize=8)
        ax.text(1.02, 2.62, "A100 is better", ha="left", fontsize=8)
        ax.set(title=phase, xlim=(0.2, 1.9), ylim=(-0.45, 2.85), xlabel="H100 / A100")
        ax.set_yticks(range(3), reversed(METRICS))
        ax.grid(axis="y", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    return fig


def config_chart(configs, phases):
    """Highlights the combination of the GPUs that won the two phases."""
    names = list(dict.fromkeys(configs["trace"]))
    metrics = {"latency_median_s": "median latency", "wh_per_1000_requests": "energy", "usd_per_1000_requests": "cost"}
    fig, axes = plt.subplots(len(names), 3, figsize=(10, 1.75 * len(names) + 0.4), sharey=True, squeeze=False)
    for row, name in zip(axes, names):
        df = configs[configs["trace"] == name].set_index("config")
        best = tuple(phases[phases["trace"] == name].set_index("phase")["best"][list(PHASES)])
        for ax, (column, title) in zip(row, metrics.items()):
            value = (df[column] / df.loc["A100 only", column]).iloc[::-1]
            colors = [AQUA if CONFIGS[c] == best else NEUTRAL for c in value.index]
            ax.barh(value.index, value, color=colors, height=0.62)
            for y, v in enumerate(value):
                ax.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=8)
            ax.set(title=f"{name}: {title}", xlim=(0, 1.5), xticks=[])
            ax.grid(False)
            ax.spines["bottom"].set_visible(False)
    return fig


def main():
    results, phases, configs, measured = {}, [], [], []
    for trace in traces():
        name = trace["trace_id"]
        if name not in MEASURED:
            continue
        df = load(trace, ["arrival_s", "num_input_tokens", "num_output_tokens"])
        results[name] = df, {gpu: simulate(df, gpu) for gpu in GPUS}
    for name, (df, times) in results.items():
        for phase in PHASES:
            phases.append(phase_row(name, phase, df, times))
            measured.append(measured_row(name, phase, phases[-1]))
        configs += [config_row(name, config, df, times) for config in CONFIGS]
    phases, configs, measured = pd.DataFrame(phases), pd.DataFrame(configs), pd.DataFrame(measured)

    report = Report("splitwise", "Splitwise scenario: A100 or H100 for Llama 2 70B?", f"""
Every request of the Splitwise traces (`azure-2023/code`, `azure-2023/conv`) simulated with Kavier on an A100 and an H100 (SXM, 80 GB).
Prices: ${PRICE['A100']:.2f} and ${PRICE['H100']:.2f} per GPU hour (Splitwise, Table I). Power of a busy GPU: {watt('A100'):.0f} W and
{watt('H100'):.0f} W (Kavier).

**Compare the GPUs, do not use the latencies as predictions.** Kavier runs one request at a time on one GPU, without batching and
queueing, and does not check the memory: Llama 2 70B needs 140 GB in 16 bit, so at least two of these GPUs.
""", out_dir=OUT_DIR)
    two = lambda x: f"{x:.2f}"  # noqa: E731
    sig = lambda x: f"{x:.3g}"  # noqa: E731
    report.chart(phase_chart(phases, measured), "gpu_per_phase",
                 "H100 compared with the A100 in each phase, one dot per trace. Left of the line the H100 needs less, right of it the A100")
    report.table(phases, "gpu_per_phase", "Best GPU per phase (Kavier)", {
        "trace": ("Trace", None), "phase": ("Phase", None), "time_a100": ("ms per token, A100", sig), "time_h100": ("H100", sig),
        "energy_a100": ("Wh per 1M tokens, A100", num), "energy_h100": ("H100", num), "cost_a100": ("$ per 1M tokens, A100", two),
        "cost_h100": ("H100", two), "time_best": ("Faster", None), "energy_best": ("Less energy", None), "cost_best": ("Cheaper", None),
        "best": ("Best (2 of 3)", None)})
    report.table(measured, "gpu_per_phase_measured", "The same choice with measured speeds", {
        "trace": ("Trace", None), "phase": ("Phase", None), "measured_ms_a100": ("Measured ms, A100", num), "measured_ms_h100": ("H100", num),
        **{f"{m}_h100_vs_a100": (f"H100 / A100: {m}", two) for m in METRICS}, "best": ("Best (2 of 3)", None),
        "best_kavier": ("Best with Kavier", None)})
    report.text("Measured: median time to the first token (prefill) and between tokens (decode) of Llama 70B on machines with 8 GPUs (Splitwise, "
                "Table IV). The energy uses Kavier's power for both phases; the paper found that a decode draws less than that. "
                "For the decode of the code trace the paper prints a ratio of 0.70, but its own 52 and 31 ms give 0.60; the A100 wins with both.")
    report.chart(config_chart(configs, phases), "configurations", "The four ways to combine the GPUs, relative to A100 only (lower is better). "
                 "Green: the best GPU of each phase")
    report.table(configs, "configurations", "Whole requests", {
        "trace": ("Trace", None), "config": ("GPUs", None), "ttft_median_s": ("Median time to first token (s)", two),
        "latency_median_s": ("Median latency (s)", two), "latency_p99_s": ("p99 latency (s)", two),
        "kv_copy_median_ms": ("Copy of the KV cache, median (ms)", num), "wh_per_1000_requests": ("Wh per 1000 requests", num),
        "usd_per_1000_requests": ("$ per 1000 requests", two), "prefill_gpus_busy": ("GPUs busy with prefill", lambda x: num(x, 1)),
        "decode_gpus_busy": ("GPUs busy with decode", lambda x: num(x, 1))})
    report.text("GPUs busy: average over the trace at its real arrival rate, with one request at a time per GPU. Batching lowers it a lot, above "
                "all for the decode.")
    report.write()
    print(phases[["trace", "phase", *(f"{m}_best" for m in METRICS), "best"]].to_string(index=False))


if __name__ == "__main__":
    main()
