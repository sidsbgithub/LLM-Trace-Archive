#!/usr/bin/env python3
"""Why Swiss AI fails more often than GitHub Copilot -> analysis_results/failure_comparison/ (numbers.json and charts).

failure_comparison_pdf.py turns the result into the PDF report.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BLUE, GRID, INK2, NEUTRAL, ORANGE, OUT_DIR, load, traces

OUT = OUT_DIR / "failure_comparison"
SA, GH = "swissai/all", "ghcp-2026/coding-agent"
NAME = {SA: "Swiss AI", GH: "GitHub Copilot"}
COLOR = {SA: BLUE, GH: ORANGE}
FAST = 0.1  # s: an error this fast never reached a GPU
MIN_REQUESTS = 100  # an hour or day with fewer requests gets no error rate
TOP_DAYS = 10
LOAD_BINS = [0, 1, 2, 5, 10, 30, 100, np.inf]
LOAD_LABELS = ["< 1×", "1–2×", "2–5×", "5–10×", "10–30×", "30–100×", "> 100×"]
LATENCY_BANDS = [0, 0.1, 1, 1.25, 1.5, 30, 1795, 1810, np.inf]
LATENCY_LABELS = ["under 0.1 s", "0.1–1 s", "1–1.25 s", "1.25–1.5 s", "1.5–30 s", "30 s – 30 min", "about 30 min", "over 30 min"]
COLUMNS = ["arrival_s", "model_id", "status", "latency_s", "num_input_tokens", "num_output_tokens"]


def prepare(trace, extra=()):
    df = load(trace, COLUMNS + list(extra))
    df["t"] = pd.Timestamp(trace["start_time_utc"]) + pd.to_timedelta(df["arrival_s"], unit="s")
    df["err"] = (df["status"] == "error").to_numpy()
    df["fast"] = df["err"] & (df["latency_s"] < FAST)
    df["hour"], df["day"] = df["t"].dt.floor("h"), df["t"].dt.floor("D")
    return df


def per(df, *keys):
    return df.groupby(list(keys), observed=True).agg(n=("err", "size"), e=("err", "sum"), fast=("fast", "sum"))


def headline(df):
    e, ok = df[df["err"]], df[df["status"] == "ok"]
    days = per(df, "day")
    return {
        "requests": len(df), "errors": int(df["err"].sum()), "error_rate": df["err"].mean(),
        "cancelled_rate": (df["status"] == "cancelled").mean(),
        "first_day": str(df["t"].min().date()), "last_day": str(df["t"].max().date()), "days_with_requests": len(days),
        "models": int(df["model_id"].nunique()), "median_requests_per_day": days["n"].median(),
        "max_requests_per_day": int(days["n"].max()),
        "error_latency_p50": e["latency_s"].median(), "ok_latency_p50": ok["latency_s"].median(),
        "errors_under_100ms": (e["latency_s"] < FAST).mean(), "errors_over_30s": (e["latency_s"] > 30).mean(),
        "errors_with_output_tokens": (e["num_output_tokens"] > 0).mean(),
        "errors_without_token_counts": (e["num_input_tokens"].isna() | e["num_output_tokens"].isna()).mean(),
        "error_latency_bands": dict(zip(LATENCY_LABELS, (pd.cut(e["latency_s"], LATENCY_BANDS, labels=LATENCY_LABELS).value_counts(sort=False)
                                                       / len(e)).to_numpy())),
        "ok_requests_about_30_min": int(((ok["latency_s"] > 1795) & (ok["latency_s"] <= 1810)).sum()),
    }


def concentration(df):
    """How the errors are spread over the hours that have requests."""
    h, d = per(df, "hour"), per(df, "day")
    errs = h["e"].sort_values(ascending=False).to_numpy()
    cum = np.cumsum(errs) / errs.sum()
    active = h[h["n"] >= MIN_REQUESTS]
    rate = active["e"] / active["n"]
    drate = (d["e"] / d["n"])[d["n"] >= MIN_REQUESTS]
    top_days = d["e"].sort_values(ascending=False)
    return {
        "hours": len(h), "errors_in_worst_1pct_hours": cum[max(1, len(h) // 100) - 1],
        "errors_in_worst_10pct_hours": cum[max(1, len(h) // 10) - 1],
        "hours_for_half_of_errors": int(np.searchsorted(cum, 0.5) + 1),
        "hours_with_rate_over_10pct": (rate > 0.1).mean(), "hours_with_rate_over_50pct": (rate > 0.5).mean(),
        "median_hourly_error_rate": rate.median(), "median_daily_error_rate": drate.median(),
        "days_with_rate_over_10pct": (drate > 0.1).mean(),
        "errors_in_worst_10_days": top_days.head(TOP_DAYS).sum() / top_days.sum(),
        "_curve": (np.arange(1, len(errs) + 1) / len(errs), cum),
    }


def incidents(df):
    """Runs of consecutive hours with >= MIN_REQUESTS requests and an error rate of 50% or more."""
    h = per(df, "hour")
    bad = h[(h["n"] >= MIN_REQUESTS) & (h["e"] >= 0.5 * h["n"])].reset_index()
    if bad.empty:
        return {"count": 0, "hours": 0, "share_of_errors": 0.0, "longest_h": 0, "median_h": 0, "list": []}
    bad["g"] = (bad["hour"].diff() != pd.Timedelta("1h")).cumsum()
    inc = bad.groupby("g").agg(start=("hour", "min"), end=("hour", "max"), hours=("hour", "size"), n=("n", "sum"), e=("e", "sum"))
    by_model = df[df["err"]].groupby(["hour", "model_id"], observed=True).size()
    rows = []
    for r in inc.sort_values("e", ascending=False).itertuples():
        m = by_model.loc[r.start:r.end].groupby(level="model_id", observed=True).sum()
        rows.append({"start": str(r.start)[:16], "hours": int(r.hours), "requests": int(r.n), "errors": int(r.e),
                     "error_rate": r.e / r.n, "main_model": m.idxmax(), "main_model_share": m.max() / m.sum()})
    outside = ~df["hour"].isin(bad["hour"]).to_numpy()
    active = h[h["n"] >= MIN_REQUESTS]
    return {"count": len(inc), "hours": int(inc["hours"].sum()), "share_of_errors": inc["e"].sum() / df["err"].sum(),
            "share_of_requests": 1 - outside.mean(), "error_rate_outside": df["err"].to_numpy()[outside].mean(),
            "active_hours_without_errors": (active["e"] == 0).mean(),
            "longest_h": int(inc["hours"].max()), "median_h": float(inc["hours"].median()), "list": rows[:15]}


def load_vs_errors(df, min_requests=10_000):
    """Error rate of a model in an hour against that model's mean hourly load in the 7 days before (hours without requests count).

    Only for models with min_requests requests that do not always fail, and only hours with 7 days of history.
    """
    mh = per(df, "model_id", "hour").reset_index()
    totals = mh.groupby("model_id", observed=True)[["n", "e"]].sum()
    keep = totals.index[(totals["n"] >= min_requests) & (totals["e"] < totals["n"])]
    parts = []
    for m in keep:
        s = mh[mh["model_id"] == m].set_index("hour")[["n", "e", "fast"]]
        full = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="h"), fill_value=0)
        full["ratio"] = full["n"] / full["n"].rolling(168, min_periods=168).mean().shift(1)
        parts.append(full[full["n"] > 0])
    mh = pd.concat(parts).dropna(subset=["ratio"])
    mh["bin"] = pd.cut(mh["ratio"], LOAD_BINS, labels=LOAD_LABELS, right=False)
    g = mh.groupby("bin", observed=False)[["n", "e", "fast"]].sum()
    return {"models": len(keep), "bins": [{"load": str(b), "requests": int(r.n), "share_of_requests": r.n / g["n"].sum(),
                                            "error_rate": r.e / r.n if r.n else None, "fast_error_rate": r.fast / r.n if r.n else None}
                                           for b, r in g.iterrows()]}


def clustering(df):
    """Does a request fail more often when the previous request to the same model failed?"""
    s = df.sort_values(["model_id", "arrival_s"], kind="stable")
    same = s["model_id"].eq(s["model_id"].shift()).to_numpy()
    e = s["err"].to_numpy()
    prev = np.r_[False, e[:-1]]
    return {"p_error_after_error": e[same & prev].mean(), "p_error_after_ok": e[same & ~prev].mean()}


def model_groups(df):
    m = per(df, "model_id").reset_index()
    m["rate"] = m["e"] / m["n"]
    name = m["model_id"].astype(str).str.lower()
    inhouse = name.str.contains("apertus|ethel|swissai")
    m["group"] = np.where(m["rate"] == 1, "always fails (typo, removed model)",
                          np.where(inhouse, "in-house models and checkpoints", "public open-weight models"))
    g = m.groupby("group")[["n", "e"]].sum()
    g["models"] = m.groupby("group").size()
    total = df["err"].sum()
    groups = [{"group": k, "models": int(r.models), "requests": int(r.n), "error_rate": r.e / r.n, "share_of_errors": r.e / total}
              for k, r in g.sort_values("n", ascending=False).iterrows()]
    top = m.sort_values("n", ascending=False).head(10)
    return {"groups": groups, "always_failing_models": int((m["rate"] == 1).sum()), "models": len(m),
            "models_over_50pct": int((m["rate"] > 0.5).sum()),
            "top": [{"model": r.model_id, "requests": int(r.n), "error_rate": r.rate} for r in top.itertuples()]}


def filters(df):
    mr = df.groupby("model_id", observed=True)["err"].mean()
    dead = df["model_id"].map(mr).eq(1).fillna(False).astype(bool).to_numpy()
    fast = df["fast"].to_numpy()
    d = df.groupby("day")["err"].sum()
    top = df["day"].isin(d.sort_values(ascending=False).head(TOP_DAYS).index).to_numpy() if df["day"].nunique() > 3 * TOP_DAYS else None
    minute = df["t"].dt.floor("min")
    pm = minute.value_counts()
    busy = minute.map(pm).gt(pm.quantile(0.99)).to_numpy()
    err = df["err"].to_numpy()

    def rate(drop):
        keep = ~drop
        return {"error_rate": err[keep].mean(), "kept": keep.mean()}

    none = np.zeros(len(df), bool)
    out = {"nothing removed": rate(none), "errors under 0.1 s": rate(fast), "models that always fail": rate(dead),
           "busiest 1% of minutes": rate(busy), "fast errors + always-failing models": rate(fast | dead)}
    if top is not None:
        out["10 days with most errors"] = rate(top)
        out["fast errors + always-failing models + 10 worst days"] = rate(fast | dead | top)
    return out


def top_days(df):
    d = per(df, "day")
    md = per(df[df["day"].isin(d["e"].nlargest(TOP_DAYS).index)], "day", "model_id").reset_index()
    rows = []
    for day, r in d.loc[d["e"].nlargest(TOP_DAYS).index].iterrows():
        m = md[md["day"] == day].sort_values("e", ascending=False).iloc[0]
        rows.append({"day": str(day.date()), "requests": int(r.n), "errors": int(r.e), "error_rate": r.e / r.n,
                     "main_model": m.model_id, "main_model_requests": int(m.n), "main_model_error_rate": m.e / m.n,
                     "main_model_share_of_errors": m.e / r.e, "errors_under_100ms": r.fast / r.e})
    return sorted(rows, key=lambda r: r["day"])


def copilot_extra(df):
    ini = df.groupby("initiator", observed=True)["err"].agg(["size", "mean", "sum"])
    s = df.sort_values(["session_id", "arrival_s"], kind="stable")
    same = s["session_id"].eq(s["session_id"].shift(-1)).to_numpy()
    same_turn = same & s["turn_id"].eq(s["turn_id"].shift(-1)).to_numpy()
    e = s["err"].to_numpy()
    nxt = s["status"].shift(-1).astype(str).to_numpy()
    gap = (s["arrival_s"].shift(-1) - s["arrival_s"]).to_numpy()
    sess = df.groupby("session_id")["err"].agg(["sum", "size"])
    return {
        "initiator": {k: {"requests": int(r["size"]), "error_rate": r["mean"], "share_of_errors": r["sum"] / e.sum()} for k, r in ini.iterrows()},
        "errors_followed_by_call_in_session": same[e].mean(), "next_call_ok_after_error": (nxt[e & same] == "ok").mean(),
        "next_call_same_turn_after_error": same_turn[e].mean(),
        "next_call_status_after_error": pd.Series(nxt[e & same]).value_counts(normalize=True).to_dict(), "gap_to_next_call_after_error_s": float(np.median(gap[e & same])),
        "sessions": len(sess), "sessions_with_error": (sess["sum"] > 0).mean(), "sessions_only_errors": (sess["sum"] == sess["size"]).mean(),
    }


def monthly(df):
    m = per(df, df["t"].dt.strftime("%Y-%m").rename("month"))
    return [{"month": k, "requests": int(r.n), "error_rate": r.e / r.n} for k, r in m.iterrows()]


# ---- charts ----

def pct_axis(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(lambda x, _: f"{x * 100:g}%")


def save(fig, name):
    fig.savefig(OUT / name)
    plt.close(fig)


def chart_latency(data):
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    for tid, df in data.items():
        lat = np.sort(df.loc[df["err"], "latency_s"].dropna().to_numpy())
        lat = np.clip(lat, 1e-3, None)
        y = np.arange(1, len(lat) + 1) / len(lat)
        idx = np.unique(np.linspace(0, len(lat) - 1, 4000).astype(int))
        ax.plot(lat[idx], y[idx], color=COLOR[tid], label=f"{NAME[tid]} errors")
    for x, label in ((FAST, "0.1 s"), (1.3, "1.3 s"), (1800, "30 min")):
        ax.axvline(x, color=INK2, linewidth=0.8, linestyle="--")
        ax.text(x * 1.12, 0.04, label, color=INK2, fontsize=7.5)
    ax.set(xscale="log", xlim=(1e-3, 1e4), ylim=(0, 1), xlabel="Latency of the failed request (s, log scale)",
           ylabel="Share of errors", title="How long a request takes before it fails")
    pct_axis(ax)
    ax.legend(loc="upper left")
    save(fig, "error_latency_cdf.png")


def chart_swiss_daily(df, top):
    d = per(df, "day")
    d = d[d.index >= pd.Timestamp("2024-11-01", tz="UTC")]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 3.4), sharex=True, height_ratios=[1, 1.3])
    worst = d.index.isin(pd.to_datetime([r["day"] for r in top]).tz_localize("UTC"))
    a1.bar(d.index, d["n"], width=0.9, color=np.where(worst, BLUE, NEUTRAL))
    a1.set(yscale="log", ylabel="Requests per day", title="Swiss AI: requests per day (blue: the 10 days with most errors)")
    r = (d["e"] / d["n"]).where(d["n"] >= MIN_REQUESTS)
    a2.plot(r.index, r, color=BLUE, linewidth=1)
    a2.scatter(r.index[worst], r[worst], color=BLUE, s=22, zorder=3, edgecolor="white", linewidth=1)
    a2.set(ylim=(0, 1), ylabel="Error rate", title="Error rate per day (days with at least 100 requests)")
    pct_axis(a2)
    save(fig, "swissai_daily.png")


def chart_copilot_hourly(df):
    h = per(df, "hour")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 3.2), sharex=True)
    a1.bar(h.index, h["n"], width=1 / 24 * 0.85, color=NEUTRAL)
    a1.set(ylabel="Requests per hour", title="GitHub Copilot: requests per hour")
    r = (h["e"] / h["n"]).where(h["n"] >= MIN_REQUESTS)
    a2.plot(r.index, r, color=ORANGE, linewidth=1.5)
    a2.set(ylim=(0, 0.02), ylabel="Error rate", title="Error rate per hour (note the scale: at most 2%)")
    pct_axis(a2)
    a2.xaxis.set_major_formatter(matplotlib_dates("%a %d %b"))
    save(fig, "copilot_hourly.png")


def chart_concentration(conc):
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    for tid, c in conc.items():
        x, y = c["_curve"]
        ax.plot(x, y, color=COLOR[tid], label=NAME[tid])
    even = np.geomspace(1e-3, 1, 200)
    ax.plot(even, even, color=NEUTRAL, linewidth=1, linestyle="--")
    ax.text(0.12, 0.05, "every hour the same share of errors", color=INK2, fontsize=7.5)
    ax.set(xscale="log", xlim=(1e-3, 1), ylim=(0, 1), xlabel="Share of the hours with requests, worst hours first (log scale)",
           ylabel="Share of all errors", title="How concentrated the errors are in time")
    pct_axis(ax)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x * 100:g}%")
    ax.legend(loc="upper left")
    save(fig, "error_concentration.png")


def chart_load(v):
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    x = np.arange(len(LOAD_LABELS))
    rates = [b["error_rate"] for b in v["bins"]]
    ax.bar(x, rates, width=0.62, color=BLUE)
    for xx, b in zip(x, v["bins"]):
        ax.text(xx, b["error_rate"] + 0.004, f"{b['error_rate']:.1%}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(x, LOAD_LABELS)
    ax.grid(axis="x", visible=False)
    ax.set(xlabel="Requests to a model in an hour ÷ that model's mean hourly requests in the 7 days before", ylabel="Error rate",
           title="Swiss AI: error rate against sudden load (per model and hour)")
    pct_axis(ax)
    save(fig, "error_rate_vs_load.png")


def chart_july(df):
    x = df[(df["model_id"] == "Qwen/Qwen3-32B") & (df["t"] >= pd.Timestamp("2025-07-12 16:00", tz="UTC"))
           & (df["t"] < pd.Timestamp("2025-07-13 21:00", tz="UTC"))]
    h = x.groupby("hour").agg(n=("err", "size"), e=("err", "sum"))
    lat = x[~x["err"]].groupby("hour")["latency_s"].median()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 3.3), sharex=True, height_ratios=[1.4, 1])
    w = 1 / 24 * 0.85
    a1.bar(h.index, h["n"] - h["e"], width=w, color=NEUTRAL, label="succeeded")
    a1.bar(h.index, h["e"], width=w, bottom=h["n"] - h["e"], color=BLUE, label="failed")
    a1.set(ylabel="Requests per hour", title="Qwen3-32B on Swiss AI, 12–13 July 2025 (UTC)")
    a1.legend(loc="upper right", ncols=2)
    a2.plot(lat.index, lat, color=INK2, marker="o", markersize=4, linewidth=1.5)
    a2.set(ylabel="Seconds", title="Median latency of the requests that succeeded")
    import matplotlib.dates as mdates
    a2.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
    a2.xaxis.set_major_formatter(matplotlib_dates("%H:00\n%d Jul"))
    save(fig, "july_12_13_qwen3_32b.png")


def matplotlib_dates(fmt):
    import matplotlib.dates as mdates
    return mdates.DateFormatter(fmt)


def chart_models(models):
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for ax, (tid, m) in zip(axes, models.items()):
        top = m["top"][::-1]
        names = [t["model"].split("/")[-1].replace("-Instruct", "").replace("-Distill", "") for t in top]
        rates = [t["error_rate"] for t in top]
        ax.barh(names, rates, color=COLOR[tid], height=0.7)
        for y, r in enumerate(rates):
            ax.text(r + max(rates) * 0.02, y, f"{r:.1%}" if r >= 0.001 else f"{r:.2%}", va="center", fontsize=7, color=INK2)
        ax.set(title=f"{NAME[tid].replace('GitHub ', '')}: 10 most used models", xlabel="Error rate", xlim=(0, max(rates) * 1.25))
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", labelsize=7.5)
        pct_axis(ax, "x")
    save(fig, "error_rate_by_model.png")


def chart_filters(flt):
    steps = ["nothing removed", "errors under 0.1 s", "models that always fail", "busiest 1% of minutes",
             "10 days with most errors", "fast errors + always-failing models",
             "fast errors + always-failing models + 10 worst days"]
    fig, ax = plt.subplots(figsize=(6.6, 3.1))
    y = np.arange(len(steps))[::-1]
    h = 0.38
    for i, tid in enumerate((SA, GH)):
        vals = [flt[tid].get(s, {}).get("error_rate", np.nan) for s in steps]
        ax.barh(y + (0.5 - i) * (h + 0.03), vals, height=h, color=COLOR[tid], label=NAME[tid])
        for yy, v in zip(y, vals):
            ax.text((0 if np.isnan(v) else v) + 0.002, yy + (0.5 - i) * (h + 0.03),
                    "n/a (one-week trace)" if np.isnan(v) else f"{v:.1%}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y, ["Nothing removed", "Without errors under 0.1 s", "Without models that always fail",
                      "Without the busiest 1% of minutes", "Without the 10 days with most errors",
                      "Without fast errors and always-failing models", "Without all three"])
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, 0.19), xlabel="Error rate", title="Error rate after removing suspect requests")
    pct_axis(ax, "x")
    ax.legend(loc="lower right")
    save(fig, "error_rate_after_filters.png")


def plain(x):
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items() if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {t["trace_id"]: t for t in traces()}
    data = {SA: prepare(meta[SA]), GH: prepare(meta[GH], ["session_id", "turn_id", "initiator"])}
    res = {"traces": {tid: {"description": meta[tid]["description"], "status_mapping": meta[tid]["status_mapping"]} for tid in data}}
    conc, lv, models, flt = {}, {}, {}, {}
    for tid, df in data.items():
        print(f"  {tid}")
        conc[tid] = concentration(df)
        if tid == SA:  # the Copilot trace is one week long: no week of history to compare with
            lv[tid] = load_vs_errors(df)
        models[tid] = model_groups(df)
        flt[tid] = filters(df)
        res[tid] = {"headline": headline(df), "concentration": conc[tid], "incidents": incidents(df), "load": lv.get(tid),
                    "clustering": clustering(df), "models": models[tid], "filters": flt[tid]}
    res[SA]["top_days"] = top_days(data[SA])
    res[SA]["monthly"] = monthly(data[SA])
    res[GH]["copilot"] = copilot_extra(data[GH])
    (OUT / "numbers.json").write_text(json.dumps(plain(res), indent=1, default=str))

    chart_latency(data)
    chart_swiss_daily(data[SA], res[SA]["top_days"])
    chart_copilot_hourly(data[GH])
    chart_concentration(conc)
    chart_load(lv[SA])
    chart_july(data[SA])
    chart_models(models)
    chart_filters(flt)
    print(f"  -> {OUT}")


if __name__ == "__main__":
    main()
