#!/usr/bin/env python3
"""Share of input and output tokens in every trace -> analysis_results/token_share/"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BLUE, ORANGE, Report, load, num, pct, traces


def analyze(trace):
    df = load(trace, ["num_input_tokens", "num_output_tokens"]).dropna()
    i, o = df["num_input_tokens"].to_numpy(float), df["num_output_tokens"].to_numpy(float)
    total = i + o
    share = i[total > 0] / total[total > 0]
    return {"trace": trace["trace_id"], "requests": len(df), "input_tokens": i.sum(), "output_tokens": o.sum(),
            "input_share": i.sum() / total.sum(), "output_share": o.sum() / total.sum(),
            "median_request_input_share": np.median(share), "requests_with_more_output_than_input": (o > i).mean()}


def main():
    report = Report("token_share", "Input and output tokens", """
Share of the tokens that are input (prompt, with history) and output (generated). Requests without token counts are left out.
The share of a trace adds up all tokens, so long requests count more; the median request share gives every request the same weight.
""")
    df = pd.DataFrame([analyze(t) for t in traces()])
    order = df.sort_values("input_share").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(df) + 1.1))
    ax.barh(order["trace"], order["input_share"], color=BLUE, height=0.66, edgecolor="white", linewidth=1.5, label="input tokens")
    ax.barh(order["trace"], order["output_share"], left=order["input_share"], color=ORANGE, height=0.66, edgecolor="white",
            linewidth=1.5, label="output tokens")
    for y, x in enumerate(order["input_share"]):
        if x > 0.12:
            ax.text(0.01, y, f"{x:.1%}", va="center", color="white", fontsize=8)
        ax.text(1.01, y, f"{1 - x:.1%}", va="center", fontsize=8)
    ax.set(xlim=(0, 1), xticks=[])
    ax.grid(False)
    ax.margins(y=0.01)
    ax.spines[["left", "bottom"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper right", ncols=2)
    report.chart(fig, "token_share", "Share of input and output tokens in each trace (the number on the right is the output share)")
    report.table(df, "token_share", "Tokens per trace", {
        "trace": ("Trace", None), "requests": ("Requests", num), "input_tokens": ("Input tokens", num),
        "output_tokens": ("Output tokens", num), "input_share": ("Input", pct), "output_share": ("Output", pct),
        "median_request_input_share": ("Input, median request", pct),
        "requests_with_more_output_than_input": ("Requests with more output than input", pct)})
    report.write()


if __name__ == "__main__":
    main()
