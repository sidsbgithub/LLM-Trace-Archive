"""Graphs of the site, drawn with matplotlib in the plain style of the Workflow Trace Archive trace pages:
white background, light grid, grey frame, one black line per graph."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap, LogNorm  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

INK, GRID, FRAME, MUTED, BAR = "#222222", "#e3e3e3", "#9a9a9a", "#555555", "#0280c9"
# Up to three traces at once on the compare page (drawn in the browser by static/compare.js) and in cdf_multi: slots 1-3
# of the validated categorical palette, each with its own line style, so the lines differ by more than colour.
SLOTS = [("#257de0", "-"), ("#f47230", "--"), ("#00b894", ":")]
DPI = 130
SIZE = (6.4, 4.2)
BLUES = ListedColormap(plt.cm.Blues(np.linspace(0.25, 1.0, 256)))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 10,
    "axes.edgecolor": FRAME, "axes.linewidth": 0.8, "axes.labelcolor": INK,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 9, "savefig.facecolor": "white",
})

THOUSANDS = FuncFormatter(lambda v, _: f"{v:,.0f}" if abs(v) >= 1 or v == 0 else f"{v:g}")


def save(fig, path: Path, transparent=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, transparent=transparent)
    plt.close(fig)


def finite(values) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    return v[np.isfinite(v)]


def ecdf(values, points=2000):
    """(x, y) of the empirical CDF, thinned to about `points` steps; y is exact at every x."""
    v = np.sort(finite(values))
    if not len(v):
        return None
    x = np.unique(v[np.linspace(0, len(v) - 1, points).round().astype(int)] if len(v) > points else v)
    y = np.searchsorted(v, x, side="right") / len(v)
    return x, y


def wants_log(x) -> bool:
    pos = x[x > 0]
    return len(pos) > 1 and pos.max() / pos.min() >= 100


def step(ax, x, y, log, **kw):
    """CDF as a step line that rises from 0 at the first value, so a trace with one distinct value still shows as a
    vertical line. On a log axis the values <= 0 cannot be drawn: the line rises from their share instead."""
    y0 = 0.0
    if log:
        keep = x > 0
        if not keep.all():
            y0 = float(y[~keep][-1])
        x, y = x[keep], y[keep]
    if not len(x):
        return
    ax.step(np.r_[x[0], x], np.r_[y0, y], where="post", **kw)


def cdf(values, path: Path, xlabel: str, ylabel: str, log=None):
    pts = ecdf(values)
    fig, ax = plt.subplots(figsize=SIZE)
    x, y = pts
    log = wants_log(x) if log is None else log
    step(ax, x, y, log, color=INK, lw=1.6)
    if log:
        ax.set_xscale("log")
    else:
        ax.xaxis.set_major_formatter(THOUSANDS)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    save(fig, path)


def cdf_multi(series: list[tuple[str, np.ndarray]], path: Path, xlabel: str, ylabel: str, log=None):
    """Several CDFs in one graph (at most three), with a legend."""
    fig, ax = plt.subplots(figsize=SIZE)
    allx = np.concatenate([finite(v) for _, v in series])
    log = wants_log(allx) if log is None else log
    for (label, values), (color, ls) in zip(series, SLOTS):
        x, y = ecdf(values)
        step(ax, x, y, log, color=color, ls=ls, lw=1.8, label=f"{label} ({len(finite(values)):,})")
    if log:
        ax.set_xscale("log")
    else:
        ax.xaxis.set_major_formatter(THOUSANDS)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, path)


UNITS = [(1, "second"), (60, "minute"), (3600, "hour"), (86400, "day")]


def arrival_units(times_s) -> list[tuple[int, str]]:
    """The granularities of the arrival graph that the trace spans at least twice; shorter ones are left out."""
    t = finite(times_s)
    span = t.max() - t.min() if len(t) else 0
    return [(unit, name) for unit, name in UNITS if span >= 2 * unit]


def arrival_grid(times_s, path: Path, noun: str):
    """Arrivals per second, minute, hour and day, as in the WTA job arrival graph: one sub-plot per granularity the
    trace spans; four make a 2x2 grid, fewer one row."""
    t = finite(times_s)
    t0, units = t.min(), arrival_units(t)
    rows, cols = (2, 2) if len(units) == 4 else (1, len(units))
    fig, axes = plt.subplots(rows, cols, figsize=(9 if cols < 3 else 12, 3.1 * rows + 0.3), squeeze=False)
    for ax, (unit, name) in zip(axes.flat, units):
        counts = np.bincount(((t - t0) // unit).astype(np.int64))
        many = len(counts) > 3000
        ax.plot(np.arange(len(counts)), counts, color=INK, lw=0.5 if many else 1.0, rasterized=many)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(THOUSANDS)
        ax.xaxis.set_major_formatter(THOUSANDS)
        ax.set_xlabel(f"Time ({name})")
        ax.set_ylabel(f"# {noun}")
    fig.tight_layout()
    save(fig, path)


def token_heatmap(inp, out, path: Path):
    a, b = np.asarray(inp, dtype=float), np.asarray(out, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = np.maximum(a[ok], 1), np.maximum(b[ok], 1)
    xb = np.logspace(0, np.log10(a.max() * 1.05) + 1e-9, 60)
    yb = np.logspace(0, np.log10(b.max() * 1.05) + 1e-9, 60)
    h, xe, ye = np.histogram2d(a, b, bins=[xb, yb])
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    mesh = ax.pcolormesh(xe, ye, np.ma.masked_equal(h.T, 0), cmap=BLUES, norm=LogNorm(vmin=1, vmax=max(h.max(), 2)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Input tokens")
    ax.set_ylabel("Output tokens")
    bar = fig.colorbar(mesh, ax=ax, pad=0.02)
    bar.set_label("# Requests")
    bar.outline.set_edgecolor(FRAME)
    fig.tight_layout()
    save(fig, path)


def bars(labels, counts, path: Path, xlabel: str, ylabel: str, horizontal=False):
    labels, counts = [str(x) for x in labels], np.asarray(counts, dtype=float)
    fig, ax = plt.subplots(figsize=(SIZE[0], max(SIZE[1], 0.32 * len(labels) + 1)) if horizontal else SIZE)
    if horizontal:
        pos = np.arange(len(labels))[::-1]
        ax.barh(pos, counts, color=BAR, height=0.7)
        ax.set_yticks(pos)
        ax.set_yticklabels(labels)
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(THOUSANDS)
        ax.set_xlabel(ylabel)
        ax.set_ylabel(xlabel)
        for p, c in zip(pos, counts):
            ax.text(c, p, f" {c:,.0f}", va="center", fontsize=8, color=MUTED)
        ax.set_xlim(0, counts.max() * 1.18)
    else:
        pos = np.arange(len(labels))
        ax.bar(pos, counts, color=BAR, width=0.7)
        ax.set_xticks(pos)
        ax.set_xticklabels(labels, rotation=30 if max(map(len, labels)) > 6 else 0,
                           ha="right" if max(map(len, labels)) > 6 else "center")
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(THOUSANDS)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        for p, c in zip(pos, counts):
            ax.text(p, c, f"{c:,.0f}", ha="center", va="bottom", fontsize=8, color=MUTED)
        ax.set_ylim(0, counts.max() * 1.12)
    fig.tight_layout()
    save(fig, path)


def hour_of_day(arrival_s, start_utc: str, path: Path, noun: str):
    start = np.datetime64(start_utc.rstrip("Z"), "ms").astype(np.int64) / 1000
    hours = (((start + finite(arrival_s)) // 3600) % 24).astype(int)
    counts = np.bincount(hours, minlength=24)
    fig, ax = plt.subplots(figsize=SIZE)
    ax.bar(np.arange(24), counts, color=BAR, width=0.75)
    ax.set_xticks(range(0, 24, 3))
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(THOUSANDS)
    ax.set_xlabel("Hour of the day (UTC)")
    ax.set_ylabel(f"# {noun}")
    fig.tight_layout()
    save(fig, path)


def grouped_medians(groups: list[str], series: list[tuple[str, list[float]]], path: Path, xlabel: str, ylabel: str):
    """Median per group (x) and series (bars side by side, at most three series)."""
    fig, ax = plt.subplots(figsize=SIZE)
    width = 0.8 / len(series)
    pos = np.arange(len(groups))
    for i, ((label, values), (color, _)) in enumerate(zip(series, SLOTS)):
        vals = np.array([np.nan if v is None else v for v in values], dtype=float)
        ax.bar(pos + (i - (len(series) - 1) / 2) * width, vals, width=width * 0.92, color=color, label=label)
    ax.set_xticks(pos)
    ax.set_xticklabels(groups)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(ncol=len(series), loc="upper left")
    ax.set_ylim(0, np.nanmax([v for _, vs in series for v in vs if v is not None]) * 1.2)
    fig.tight_layout()
    save(fig, path)


# ---------------------------------------------------------------- compare page: layers on fixed axes

def banner(x, y, path: Path):
    """Home page banner: every request of the hosted traces as a dot, input tokens against output tokens."""
    fig = plt.figure(figsize=(16, 5))
    ax = fig.add_axes([0, 0, 1, 1])
    fig.patch.set_facecolor("#0a2a5c")
    ax.set_facecolor("#0a2a5c")
    lx, ly = np.log10(np.maximum(x, 1)), np.log10(np.maximum(y, 1))
    ax.scatter(lx, ly, s=3, c=lx + ly, cmap=ListedColormap(plt.cm.Blues(np.linspace(0.35, 0.95, 256))), alpha=0.35,
               linewidths=0)
    ax.set_xlim(np.percentile(lx, 0.5), np.percentile(lx, 99.9))
    ax.set_ylim(np.percentile(ly, 0.5), np.percentile(ly, 99.9))
    ax.set_axis_off()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
