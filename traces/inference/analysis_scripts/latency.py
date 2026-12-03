#!/usr/bin/env python3
"""Is a long latency due to the input or the output tokens? -> analysis_results/latency/

Only traces with a latency and both token counts, only successful requests (all, if the trace has no status).

Explained by input / output: how much of the differences in latency between requests goes along with each token count. It is R²
of a linear regression on ranks, split between the two counts with the average over both orders (Shapley / LMG), so that tokens
that grow together are shared fairly. Ranks, because a few extreme latencies would decide everything otherwise. They are taken
within each model, so a fast and a slow model are not compared with each other.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from common import BLUE, NEUTRAL, ORANGE, SEQUENTIAL, Report, has, load, num, pct, seconds, tokens, traces

MIN_REQUESTS = 100  # smaller models and heatmap cells are left out
MIN_CELLS = 10  # traces with fewer heatmap cells have too similar requests for a heatmap
TOP_MODELS = 8


def requests(trace):
    """Successful requests with latency and token counts -> DataFrame(model, latency, input, uncached, output)."""
    df = load(trace, ["model_id", "status", "latency_s", "num_input_tokens", "num_output_tokens", "num_cached_tokens"])
    if has(trace, "status"):
        df = df[df["status"] == "ok"]
    df = df.dropna(subset=["latency_s", "num_input_tokens", "num_output_tokens"])
    model = df["model_id"] if has(trace, "model_id") else pd.Series("all", index=df.index)
    out = pd.DataFrame({"model": model.astype("category"), "latency": df["latency_s"], "input": df["num_input_tokens"].astype(float),
                        "output": df["num_output_tokens"].astype(float)})
    if has(trace, "num_cached_tokens"):
        out["uncached"] = out["input"] - df["num_cached_tokens"]
    out = out[out["model"].map(out["model"].value_counts()).astype(int) >= MIN_REQUESTS]
    return out.reset_index(drop=True)


def ranks(df, columns):
    """Rank of each value within its model, from 0 to 1."""
    return df.groupby("model", observed=True)[columns].rank(pct=True)


def explained(latency, inp, out):
    """R² of rank(latency) ~ rank(input) + rank(output), split into (input, output)."""
    def corr(a, b):
        return 0.0 if a.std() < 1e-12 or b.std() < 1e-12 else float(np.corrcoef(a, b)[0, 1])
    ri, ro, rio = corr(latency, inp), corr(latency, out), corr(inp, out)
    both = max(ri**2, ro**2) if abs(rio) > 1 - 1e-9 else (ri**2 + ro**2 - 2 * ri * ro * rio) / (1 - rio**2)
    return (ri**2 + both - ro**2) / 2, (ro**2 + both - ri**2) / 2


def verdict(inp, out):
    if inp + out < 0.1:
        return "neither"
    return "output" if out >= 2 * inp else "input" if inp >= 2 * out else "both"


def effect(df, rank, vary, fix):
    """Median latency with a long `vary` (top 20 %) / with a short one (bottom 20 %), among requests with a typical `fix`."""
    typical = rank[fix].between(0.4, 0.6)
    long, short = (df["latency"][typical & m] for m in (rank[vary] >= 0.8, rank[vary] <= 0.2))
    return long.median() / short.median() if min(len(long), len(short)) >= MIN_REQUESTS else np.nan


def analyze(name, df, inp="input"):
    rank = ranks(df, ["latency", inp, "output"])
    ei, eo = explained(rank["latency"].to_numpy(), rank[inp].to_numpy(), rank["output"].to_numpy())
    slow = df["latency"] >= df["latency"].quantile(0.9)
    return {"trace": name, "requests": len(df), "latency_median_s": df["latency"].median(), "latency_p90_s": df["latency"].quantile(0.9),
            "explained_by_input": ei, "explained_by_output": eo, "not_explained": 1 - ei - eo, "main_cause": verdict(ei, eo),
            "long_vs_short_input": effect(df, rank, inp, "output"), "long_vs_short_output": effect(df, rank, "output", inp),
            "slowest_10pct_input_median": df[inp][slow].median(), "others_input_median": df[inp][~slow].median(),
            "slowest_10pct_output_median": df["output"][slow].median(), "others_output_median": df["output"][~slow].median()}


def bar_chart(rows):
    rows = rows.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.44 * len(rows) + 1.1))
    left = np.zeros(len(rows))
    for column, color, label, ink in (("explained_by_input", BLUE, "input tokens", "white"),
                                      ("explained_by_output", ORANGE, "output tokens", "white"),
                                      ("not_explained", NEUTRAL, "not explained by tokens (queueing, batching, ...)", "#191919")):
        x = rows[column].to_numpy()
        ax.barh(rows["trace"], x, left=left, color=color, height=0.62, edgecolor="white", linewidth=1.5, label=label)
        for y, (start, width) in enumerate(zip(left, x)):
            if width > 0.06:
                ax.text(start + width / 2, y, f"{width:.0%}", ha="center", va="center", color=ink, fontsize=8)
        left += x
    ax.set(xlim=(0, 1), xticks=[])
    ax.grid(False)
    ax.spines[["left", "bottom"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=3)
    return fig


def latency_grid(df):
    """Median latency per power of two of the output (rows) and input tokens (columns); NaN: too few requests."""
    df = df[(df["input"] > 0) & (df["output"] > 0)]
    x, y = (np.floor(np.log2(df[c])).astype(int) for c in ("input", "output"))
    cells = df["latency"].groupby([y, x]).agg(["median", "size"])
    grid = np.full((y.max() + 1, x.max() + 1), np.nan)
    for (j, i), v in cells["median"][cells["size"] >= MIN_REQUESTS].items():
        grid[j, i] = max(v, 1e-3)
    return grid


def heatmaps(grids):
    fig, axes = plt.subplots(1, len(grids), figsize=(4.2 * len(grids), 3.5), squeeze=False)
    for ax, (name, grid) in zip(axes[0], grids.items()):
        edges = [2.0 ** np.arange(n + 1) for n in grid.shape]
        mesh = ax.pcolormesh(edges[1], edges[0], grid, cmap=SEQUENTIAL, norm=LogNorm(np.nanmin(grid), np.nanmax(grid)),
                             edgecolor="white", linewidth=0.5)
        used = np.argwhere(~np.isnan(grid))
        (j0, i0), (j1, i1) = used.min(0), used.max(0) + 1
        ax.set(xscale="log", yscale="log", title=name, xlabel="input tokens", ylabel="output tokens",
               xlim=(edges[1][i0], edges[1][i1]), ylim=(edges[0][j0], edges[0][j1]))
        ax.grid(False)
        ax.minorticks_off()
        ax.xaxis.set_major_formatter(tokens)
        ax.yaxis.set_major_formatter(tokens)
        bar = fig.colorbar(mesh, ax=ax, label="median latency (s)")
        bar.ax.minorticks_off()
        bar.ax.yaxis.set_major_formatter("{x:g}")
        bar.outline.set_visible(False)
    return fig


def main():
    report = Report("latency", "Is a long latency due to the input or the output tokens?", """
Only traces with a latency; only successful requests (all, if the trace has no status).

- **Explained by input / output**: how much of the differences in latency between requests goes along with each token count (R² of a
  regression on ranks within each model, split fairly between the two). The rest has other causes, such as queueing, batching or
  hardware, which the traces do not record. It is a correlation, not a measurement of the prefill and decode times.
- **Main cause**: the token count that explains at least twice as much as the other one; `neither` if both together explain less
  than 10 %.
- **Long vs short**: median latency of the 20 % longest divided by that of the 20 % shortest, with the other count held at a typical
  value (middle 20 %).
- **uncached input**: GitHub Copilot logs the tokens that came from the prefix cache; only the others need a prefill.
""")
    rows, models, grids = [], [], {}
    for trace in traces():
        if not has(trace, "latency_s", "num_output_tokens"):
            continue
        name, df = trace["trace_id"], requests(trace)
        rows.append(analyze(name, df))
        if "uncached" in df:
            rows.append(analyze(f"{name} (uncached input)", df.dropna(subset=["uncached"]).reset_index(drop=True), "uncached"))
        grid = latency_grid(df)
        if np.isfinite(grid).sum() >= MIN_CELLS:
            grids[name] = grid
        if df["model"].nunique() > 1:
            for model in df["model"].value_counts().index[:TOP_MODELS]:
                part = df[df["model"] == model].reset_index(drop=True)
                models.append({**analyze(name, part), "model": model.removeprefix(trace["source_id"] + "/")})
    if not rows:
        report.text("No trace with a latency is present.")
        return report.write()
    rows = pd.DataFrame(rows)
    report.chart(bar_chart(rows), "latency_causes", "What the differences in latency between requests go along with")
    columns = {
        "requests": ("Requests", num), "latency_median_s": ("Median latency (s)", seconds), "main_cause": ("Main cause", None),
        "explained_by_input": ("Explained by input", pct), "explained_by_output": ("Explained by output", pct),
        "long_vs_short_input": ("Long vs short input", lambda x: "-" if pd.isna(x) else f"{x:.2f}x"),
        "long_vs_short_output": ("Long vs short output", lambda x: "-" if pd.isna(x) else f"{x:.2f}x")}
    report.table(rows, "latency_causes", "Cause of the latency per trace", {"trace": ("Trace", None), **columns})
    report.table(rows, "slowest_requests", "The slowest 10 % of the requests compared with the others (median tokens)", {
        "trace": ("Trace", None), "latency_p90_s": ("Slowest 10 % start at (s)", seconds),
        "slowest_10pct_input_median": ("Input, slowest 10 %", num), "others_input_median": ("Input, others", num),
        "slowest_10pct_output_median": ("Output, slowest 10 %", num), "others_output_median": ("Output, others", num)})
    if grids:
        report.chart(heatmaps(grids), "latency_by_tokens",
                     "Median latency by input and output length. Darker upwards: output matters; darker to the right: input matters. "
                     f"Cells with fewer than {MIN_REQUESTS} requests are empty; every panel has its own colour scale. The other traces "
                     "are left out, because their requests are too similar")
    if models:
        report.table(pd.DataFrame(models), "latency_causes_by_model", f"Cause of the latency for the {TOP_MODELS} most used models",
                     {"trace": ("Trace", None), "model": ("Model", None), **columns})
    report.write()


if __name__ == "__main__":
    main()
