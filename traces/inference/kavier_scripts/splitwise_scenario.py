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

import matplotlib  # noqa: E402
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


UNITS = {"time": ("ms per {}", lambda v: f"{v:.3g}"), "energy": ("Wh per 1M {}s", lambda v: f"{v:,.0f}"),
         "cost": ("$ per 1M {}s", lambda v: f"${v:.2f}")}
TOKEN = {"prefill": "input token", "decode": "output token"}
GPU_COLOR = {"A100": BLUE, "H100": ORANGE}


def bars(ax, labels, values, colors, fmt, alphas=None):
    """Horizontal bars from top to bottom, each with its value at the end."""
    y = np.arange(len(values))[::-1]
    ax.barh(y, values, color=colors, height=0.7, alpha=None if alphas is None else 1)
    if alphas is not None:  # lighter bars: draw again with transparency over a white base
        for yi, v, c, a in zip(y, values, colors, alphas):
            ax.barh(yi, v, color="white", height=0.7)
            ax.barh(yi, v, color=c, height=0.7, alpha=a)
    for yi, v in zip(y, values):
        ax.text(v, yi, " " + fmt(v), va="center", fontsize=8)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, max(values) * 1.22)
    if max(values) >= 1000:
        ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", visible=False)


def phase_chart(phases):
    """Kavier's time, energy and cost of each phase per token, on both GPUs."""
    fig, axes = plt.subplots(len(METRICS), len(PHASES), figsize=(9.5, 5.6))
    for col, phase in enumerate(PHASES):
        df = phases[phases["phase"] == phase]
        for row, metric in enumerate(METRICS):
            unit, fmt = UNITS[metric]
            labels = [f"{t.split('/')[1]}, {g}" for t in df["trace"] for g in GPUS]
            values = [v for _, r in df.iterrows() for v in (r[f"{metric}_a100"], r[f"{metric}_h100"])]
            ax = axes[row, col]
            bars(ax, labels, values, [GPU_COLOR[g] for _ in df["trace"] for g in GPUS], fmt)
            ax.set_title(f"{phase}: {metric}, {unit.format(TOKEN[phase])}")
    return fig


def measured_chart(configs, phases):
    """Median time of the first token and between tokens: Kavier next to what the paper measured."""
    names = list(MEASURED)
    fig, axes = plt.subplots(len(names), len(PHASES), figsize=(9.5, 1.55 * len(names) + 0.6), squeeze=False)
    for row, name in zip(axes, names):
        for ax, phase in zip(row, PHASES):
            if phase == "prefill":  # median time to the first token of a request
                kavier = configs[configs["trace"] == name].set_index("config")["ttft_median_s"] * 1000
                kavier = {g: kavier[f"{g} only"] for g in GPUS}
                title = "median ms to the first token"
            else:  # Kavier's decode takes the same time for every token
                r = phases[(phases["trace"] == name) & (phases["phase"] == "decode")].iloc[0]
                kavier, title = {g: r[f"time_{g.lower()}"] for g in GPUS}, "median ms between tokens"
            labels, values, colors, alphas = [], [], [], []
            for g, paper in zip(GPUS, MEASURED[name][phase]):
                labels += [f"{g}, Kavier (1 GPU)", f"{g}, measured (8 GPUs)"]
                values += [kavier[g], paper]
                colors += [GPU_COLOR[g]] * 2
                alphas += [1, 0.4]
            bars(ax, labels, values, colors, lambda v: f"{v:,.0f}", alphas)
            ax.set_title(f"{name}: {title}")
    return fig


def measured_numbers(configs, phases):
    """Ranges over the traces: Kavier / measured on the A100, and H100 speed-up, per phase."""
    out = {}
    for phase in PHASES:
        longer, kavier_up, paper_up = [], [], []
        for name, paper in MEASURED.items():
            if phase == "prefill":
                ms = configs[configs["trace"] == name].set_index("config")["ttft_median_s"] * 1000
                a, h = ms["A100 only"], ms["H100 only"]
            else:
                r = phases[(phases["trace"] == name) & (phases["phase"] == "decode")].iloc[0]
                a, h = r["time_a100"], r["time_h100"]
            longer.append(a / paper[phase][0])
            kavier_up.append(a / h)
            paper_up.append(paper[phase][0] / paper[phase][1])
        out[phase] = [" to ".join(dict.fromkeys(f"{v:.1f}" for v in (min(x), max(x)))) for x in (longer, kavier_up, paper_up)]
    return out


def config_chart(configs, phases):
    """Highlights the combination of the GPUs that won the two phases."""
    names = list(dict.fromkeys(configs["trace"]))
    metrics = {"latency_median_s": ("median latency (s)", lambda v: f"{v:.2f}"),
               "wh_per_1000_requests": ("Wh per 1,000 requests", lambda v: f"{v:,.0f}"),
               "usd_per_1000_requests": ("$ per 1,000 requests", lambda v: f"${v:.2f}")}
    fig, axes = plt.subplots(len(names), 3, figsize=(10, 1.75 * len(names) + 0.4), squeeze=False)
    for row, name in zip(axes, names):
        df = configs[configs["trace"] == name].set_index("config")
        best = tuple(phases[phases["trace"] == name].set_index("phase")["best"][list(PHASES)])
        for i, (ax, (column, (title, fmt))) in enumerate(zip(row, metrics.items())):
            bars(ax, df.index if i == 0 else [""] * len(df), df[column], [AQUA if CONFIGS[c] == best else NEUTRAL for c in df.index], fmt)
            ax.set(title=f"{name}: {title}", xticks=[])
            ax.spines["bottom"].set_visible(False)
    return fig


def captions(configs, phases):
    """Caption of each chart, for report.md and for the LaTeX figures of splitwise_latex.py."""
    nums = measured_numbers(configs, phases)
    return {
        "gpu_per_phase":
            "What one token costs in each phase, simulated with Kavier. Every request of the trace runs alone on one GPU; time is the "
            "prefill or decode time of all requests divided by their input or output tokens. Energy is that time at Kavier's power of a "
            f"busy GPU ({watt('A100'):.0f} W, {watt('H100'):.0f} W), cost that time at the GPU's price per hour. Prefill: the H100 needs "
            "less of all three. Decode: the H100 is faster, but its higher power and price make a token cost more energy and money than "
            "on the A100. Kavier's decode time per token does not depend on the request, so both traces have the same decode values",
        "kavier_vs_measured":
            "Kavier's simulated times next to the medians that the paper measured with Llama 70B (Table IV, no batching). Kavier runs "
            "the model on one GPU, the paper on a machine with 8 GPUs that splits every layer over them, so Kavier's absolute times are "
            f"much longer on the A100: {nums['prefill'][0]} times for the first token, {nums['decode'][0]} times between tokens. The "
            "choice of the GPU only uses how much faster the H100 is, and that is closer: "
            f"{nums['prefill'][1]} times (Kavier) and {nums['prefill'][2]} times (measured) for the first token, "
            f"{nums['decode'][1]} and {nums['decode'][2]} times between tokens",
        "configurations":
            "The four ways to combine the GPUs, simulated with Kavier on whole requests (lower is better). Prefill and decode of a "
            "request run on the GPU named for that phase; if the two differ, the request also waits for its KV cache to be copied at "
            f"{LINK_BYTES_PER_S / 1e9:.0f} GB/s. Latency: prefill, copy and decode of a request that runs alone. Energy and cost: GPU "
            "time of all requests at Kavier's power and the GPU's price, per 1,000 requests. Green: the best GPU of each phase combined"}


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
    caption = captions(configs, phases)
    report.chart(phase_chart(phases), "gpu_per_phase", caption["gpu_per_phase"])
    report.table(phases, "gpu_per_phase", "Best GPU per phase (Kavier)", {
        "trace": ("Trace", None), "phase": ("Phase", None), "time_a100": ("ms per token, A100", sig), "time_h100": ("H100", sig),
        "energy_a100": ("Wh per 1M tokens, A100", num), "energy_h100": ("H100", num), "cost_a100": ("$ per 1M tokens, A100", two),
        "cost_h100": ("H100", two), "time_best": ("Faster", None), "energy_best": ("Less energy", None), "cost_best": ("Cheaper", None),
        "best": ("Best (2 of 3)", None)})
    report.table(measured, "gpu_per_phase_measured", "The same choice with measured speeds", {
        "trace": ("Trace", None), "phase": ("Phase", None), "measured_ms_a100": ("Measured ms, A100", num), "measured_ms_h100": ("H100", num),
        **{f"{m}_h100_vs_a100": (f"H100 / A100: {m}", two) for m in METRICS}, "best": ("Best (2 of 3)", None),
        "best_kavier": ("Best with Kavier", None)})
    report.chart(measured_chart(configs, phases), "kavier_vs_measured", caption["kavier_vs_measured"])
    report.text("Measured: median time to the first token (prefill) and between tokens (decode) of Llama 70B on machines with 8 GPUs (Splitwise, "
                "Table IV). The energy uses Kavier's power for both phases; the paper found that a decode draws less than that. "
                "For the decode of the code trace the paper prints a ratio of 0.70, but its own 52 and 31 ms give 0.60; the A100 wins with both.")
    report.chart(config_chart(configs, phases), "configurations", caption["configurations"])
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
