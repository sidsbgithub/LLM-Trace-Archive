#!/usr/bin/env python3
"""Medians of every trace -> analysis_results/medians/"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import AQUA, BLUE, ORANGE, Report, has, load, num, seconds, tokens, traces

COLUMNS = ["num_input_tokens", "num_output_tokens", "num_cached_tokens", "image_count", "latency_s", "max_tokens"]


def analyze(trace):
    df = load(trace, [*COLUMNS, "arrival_s", "session_id", "status"])
    row = {"trace": trace["trace_id"], "requests": len(df)}
    if has(trace, "status"):  # failed and cancelled requests would lower the latency
        df.loc[df["status"] != "ok", "latency_s"] = np.nan
    for c in COLUMNS:
        for q, name in ((0.25, "p25"), (0.5, "median"), (0.75, "p75")):
            row[f"{c}_{name}"] = df[c].quantile(q) if has(trace, c) else np.nan
    row["inter_arrival_s_median"] = np.median(np.diff(df["arrival_s"])) if has(trace, "arrival_s") else np.nan
    row["requests_per_session_median"] = df["session_id"].value_counts().median() if has(trace, "session_id") else np.nan
    return row


def ranges(ax, df, column, color, offset, label):
    y = np.arange(len(df)) + offset
    low, mid, high = (df[f"{column}_{q}"].clip(lower=1e-3) for q in ("p25", "median", "p75"))
    ax.hlines(y, low, high, color=color, alpha=0.45, linewidth=3)
    ax.plot(mid, y, "o", color=color, markersize=7, markeredgecolor="white", markeredgewidth=1.2, label=label)


def main():
    report = Report("medians", "Medians", """
Median of each field, over the requests that have it. The latency only counts successful requests (or all, if the trace has no
status). The time between arrivals is the gap to the previous request of the trace. `-`: the trace does not have the field.
""")
    df = pd.DataFrame([analyze(t) for t in traces()])
    shown = df.iloc[::-1].reset_index(drop=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 0.42 * len(df) + 1.2), sharey=True, width_ratios=[1.7, 1])
    ranges(left, shown, "num_input_tokens", BLUE, 0.15, "input tokens")
    ranges(left, shown, "num_output_tokens", ORANGE, -0.15, "output tokens")
    ranges(right, shown, "latency_s", AQUA, 0, "latency")
    left.margins(y=0.02)
    left.set_yticks(range(len(shown)), shown["trace"])
    for ax, title in ((left, "Tokens per request"), (right, "Latency of successful requests (s)")):
        ax.set(xscale="log", title=title)
        ax.grid(axis="y", visible=False)
        ax.minorticks_off()
    left.xaxis.set_major_formatter(tokens)
    right.xaxis.set_major_formatter("{x:g}")
    fig.legend(*left.get_legend_handles_labels(), loc="outside upper right", ncols=2)
    report.chart(fig, "medians", "Median (dot) and middle half of the requests (line, 25th to 75th percentile); log scale")
    report.table(df, "medians", "Medians per trace", {
        "trace": ("Trace", None), "requests": ("Requests", num), "num_input_tokens_median": ("Input tokens", num),
        "num_output_tokens_median": ("Output tokens", num), "num_cached_tokens_median": ("Cached tokens", num),
        "image_count_median": ("Images", lambda x: num(x, 1)), "max_tokens_median": ("Max tokens", num),
        "latency_s_median": ("Latency (s)", seconds), "inter_arrival_s_median": ("Time between arrivals (s)", seconds),
        "requests_per_session_median": ("Requests per session", num)})
    report.write()


if __name__ == "__main__":
    main()
