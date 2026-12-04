"""Characterize the normalized fine-tuning traces.

Reads data/normalized/<source>/*.csv, prints the statistics quoted in README.md
and writes figures to figures/.

Run (from traces/fine-tuning):
    .venv/bin/python characterize.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
NORM = HERE / "data" / "normalized"
FIG = HERE / "figures"

GPU_ORDER = ["A100-80GB", "L40S", "H100-SXM", "H200 SXM"]
METHOD_ORDER = ["full", "lora", "qlora"]
METHOD_LABEL = {"full": "Full", "lora": "LoRA", "qlora": "QLoRA"}
METHOD_COLOR = {"full": "#257de0", "lora": "#f47230", "qlora": "#00b894"}
TDP_W = {"A100-80GB": 400, "L40S": 350, "H100-SXM": 700, "H200 SXM": 700}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

# Total parameters in billions (MoE: all experts). Nominal sizes from model
# cards; Gemma-4 E2B/E4B use the effective size in their name.
PARAMS_B = {
    "openai-community/gpt2": 0.124, "openai-community/gpt2-medium": 0.355,
    "openai-community/gpt2-large": 0.774, "openai-community/gpt2-xl": 1.56,
    "EleutherAI/gpt-j-6B": 6.05, "EleutherAI/gpt-neox-20b": 20.6, "EleutherAI/pythia-6.9b": 6.9,
    "Qwen/Qwen2-0.5B-Instruct": 0.49, "Qwen/Qwen2-1.5B-Instruct": 1.54, "Qwen/Qwen2-7B-Instruct": 7.6,
    "Qwen/Qwen2-57B-A14B-Instruct": 57.4, "Qwen/Qwen2-72B-Instruct": 72.7,
    "Qwen/Qwen3-0.6B": 0.6, "Qwen/Qwen3-1.7B": 1.7, "Qwen/Qwen3-4B": 4.0, "qwen3-8b": 8.2,
    "Qwen/Qwen3-14B": 14.8, "qwen3-32b": 32.8, "qwen3-30b-a3b": 30.5, "Qwen/Qwen3-235B-A22B": 235.0,
    "deepseek-ai/deepseek-llm-7b-chat": 7.0, "deepseek-ai/deepseek-llm-67b-chat": 67.0,
    "deepseek-ai/deepseek-moe-16b-chat": 16.4,
    "google/gemma-2b-it": 2.5, "google/gemma-7b-it": 8.5,
    "google/gemma-2-2b-it": 2.6, "google/gemma-2-9b-it": 9.2, "google/gemma-2-27b-it": 27.2,
    "google/gemma-3-270m-it": 0.27, "google/gemma-3-1b-it": 1.0, "google/gemma-3-4b-it": 4.3,
    "google/gemma-3-12b-it": 12.2, "google/gemma-3-27b-it": 27.4,
    "google/gemma-4-E2B-it": 2.0, "google/gemma-4-E4B-it": 4.0,
    "google/gemma-4-26B-A4B-it": 26.0, "google/gemma-4-31B-it": 31.0,
    "meta-llama/Llama-2-7b-chat-hf": 6.7, "meta-llama/Llama-2-13b-chat-hf": 13.0, "llama2-70b": 69.0,
    "llama3-8b": 8.0, "llama3.1-8b": 8.0, "llama3-70b": 70.6, "llama3.1-70b": 70.6,
    "meta-llama/Llama-3.3-70B-Instruct": 70.6,
    "mistral-7b-v0.1": 7.2, "mistralai/Mistral-7B-Instruct-v0.2": 7.2,
    "mistralai/Mistral-7B-Instruct-v0.3": 7.2, "mistralai/Ministral-8B-Instruct-2410": 8.0,
    "mistralai/Ministral-3-3B-Instruct-2512": 3.0, "mistralai/Ministral-3-8B-Instruct-2512": 8.0,
    "mistralai/Ministral-3-14B-Instruct-2512": 14.0, "mistralai/Mistral-Small-Instruct-2409": 22.2,
    "mistralai/Mistral-Small-24B-Instruct-2501": 24.0,
    "mistralai/Mistral-Small-3.2-24B-Instruct-2506": 24.0,
    "mixtral-8x7b-instruct-v0.1": 46.7, "mistralai/Mixtral-8x22B-Instruct-v0.1": 141.0,
}
SIZE_BINS = [0, 3, 10, 30, np.inf]
SIZE_LABELS = ["<3B", "3-10B", "10-30B", ">30B"]


def style(ax: plt.Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def eta_sq(df: pd.DataFrame, y: str, by: list[str]) -> float:
    """Share of variance in y explained by group means of `by`."""
    grand = df[y].mean()
    fitted = df.groupby(by, observed=True)[y].transform("mean")
    return ((fitted - grand) ** 2).sum() / ((df[y] - grand) ** 2).sum()


def load_power() -> pd.DataFrame:
    df = pd.read_csv(NORM / "power_trace" / "power_trace.csv")
    missing = set(df["model_name"]) - set(PARAMS_B)
    assert not missing, f"no parameter count for {missing}"
    df["params_b"] = df["model_name"].map(PARAMS_B)
    df["size_bin"] = pd.cut(df["params_b"], SIZE_BINS, labels=SIZE_LABELS)
    df["w_gpu"] = df["mean_total_power_w"] / df["number_gpus"]
    df["p99_w_gpu"] = df["p99_total_power_w"] / df["number_gpus"]
    df["tdp_frac"] = df["w_gpu"] / df["gpu_model"].map(TDP_W)
    return df


def power_stats(df: pd.DataFrame) -> None:
    v = df[df["is_valid"]]
    print(f"\n== power_trace: {len(df)} runs, {len(v)} valid ==")

    print("\nMedian mean power per GPU (W), [runs], by GPU x method:")
    t = v.pivot_table("w_gpu", "gpu_model", "method", "median").reindex(GPU_ORDER)
    n = v.pivot_table("w_gpu", "gpu_model", "method", "count").reindex(GPU_ORDER)
    print(t.round(0).astype("Int64").astype(str) + " [" + n.fillna(0).astype(int).astype(str) + "]")
    print("\nBy method:", v.groupby("method")["w_gpu"].median().round(0).to_dict())
    print("By GPU:   ", v.groupby("gpu_model")["w_gpu"].median().round(0).to_dict())
    print("Median mean power / TDP:", v.groupby("gpu_model")["tdp_frac"].median().round(2).to_dict())
    print("Median p99 power / TDP: ",
          (v.groupby("gpu_model")["p99_w_gpu"].median() / pd.Series(TDP_W)).round(2).dropna().to_dict())

    rho, p = spearmanr(v["params_b"], v["w_gpu"])
    print(f"\nModel size vs power per GPU, all valid runs: Spearman rho={rho:.2f} (p={p:.2f}); "
          f"sizes {v['params_b'].min()}-{v['params_b'].max()}B")
    print("Per GPU x method (n>=5): rho, slope in W per 10x params, IQR of W")
    for (g, m), s in v.groupby(["gpu_model", "method"]):
        if len(s) < 5:
            continue
        r, pp = spearmanr(s["params_b"], s["w_gpu"])
        slope = np.polyfit(np.log10(s["params_b"]), s["w_gpu"], 1)[0]
        iqr = s["w_gpu"].quantile(0.75) - s["w_gpu"].quantile(0.25)
        print(f"  {g:10s} {m:6s} n={len(s):3d} rho={r:+.2f} p={pp:.3f} "
              f"slope={slope:+6.1f} W/10x  IQR={iqr:4.0f} W")

    print("\nVariance in power per GPU explained (eta^2):")
    for by in (["size_bin"], ["method"], ["gpu_model"], ["gpu_model", "method"],
               ["gpu_model", "method", "size_bin"]):
        print(f"  {' + '.join(by):30s} {eta_sq(v, 'w_gpu', by):.2f}")

    print("\nMedian power per GPU by size bin x GPU:")
    print(v.pivot_table("w_gpu", "gpu_model", "size_bin", "median", observed=False)
          .reindex(GPU_ORDER).round(0))

    print("\nInvalid (idle, cut short) runs by GPU x method x size bin:")
    bad = df[~df["is_valid"]]
    print(bad.groupby(["gpu_model", "method"]).size().to_dict(),
          bad["size_bin"].value_counts().to_dict())


def plot_power_by_gpu_method(df: pd.DataFrame) -> None:
    v = df[df["is_valid"]]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    width, gap = 0.26, 0.02
    for i, m in enumerate(METHOD_ORDER):
        for j, g in enumerate(GPU_ORDER):
            s = v[(v["gpu_model"] == g) & (v["method"] == m)]["w_gpu"]
            if s.empty:
                continue
            x = j + (i - 1) * (width + gap)
            med, q1, q3 = s.median(), s.quantile(0.25), s.quantile(0.75)
            ax.bar(x, med, width, color=METHOD_COLOR[m],
                   label=METHOD_LABEL[m] if j == 0 else None)
            ax.vlines(x, q1, q3, color=TEXT, linewidth=1)
            ax.text(x, q3 + 4, f"{med:.0f}", ha="center", va="bottom", fontsize=7.5, color=TEXT2)
            ax.text(x, 6, f"n={len(s)}", ha="center", va="bottom", fontsize=6.5, color="white")
    ax.set_xticks(range(len(GPU_ORDER)),
                  [f"{g}\n(TDP {TDP_W[g]} W)" for g in GPU_ORDER], color=TEXT)
    ax.set_ylabel("Mean power per GPU (W)", color=TEXT2, fontsize=9)
    ax.set_title("Median power per GPU by GPU and fine-tuning method (whisker = IQR)",
                 loc="left", fontsize=10.5, color=TEXT)
    style(ax)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "power_by_gpu_method.png")
    plt.close(fig)


def plot_power_vs_size(df: pd.DataFrame) -> None:
    v = df[df["is_valid"]]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), dpi=150, sharey=True)
    for ax, g in zip(axes, GPU_ORDER):
        s = v[v["gpu_model"] == g]
        for m in METHOD_ORDER:
            sm = s[s["method"] == m]
            ax.scatter(sm["params_b"], sm["w_gpu"], s=22, color=METHOD_COLOR[m],
                       edgecolor="white", linewidth=0.6, label=METHOD_LABEL[m], zorder=3)
        rho, _ = spearmanr(s["params_b"], s["w_gpu"])
        ax.set_xscale("log")
        ax.set_xlim(0.08, 150)
        ax.set_title(f"{g}  (n={len(s)}, ρ={rho:+.2f})", loc="left", fontsize=9.5, color=TEXT)
        ax.set_xlabel("Model parameters (B, log)", color=TEXT2, fontsize=8.5)
        style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.5)
    axes[0].set_ylabel("Mean power per GPU (W)", color=TEXT2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    span = v["params_b"].max() / v["params_b"].min()
    fig.suptitle(f"Power per GPU vs model size: flat across a {span:,.0f}x size range",
                 x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout()
    fig.savefig(FIG / "power_vs_model_size.png")
    plt.close(fig)


# ACME: NODE_FAIL (25 jobs) is folded into FAILED.
STATE_ORDER = ["COMPLETED", "FAILED", "CANCELLED", "PREEMPTED"]
STATE_LABEL = {"COMPLETED": "Completed", "FAILED": "Failed", "CANCELLED": "Cancelled",
               "PREEMPTED": "Preempted"}
STATE_COLOR = {"COMPLETED": "#257de0", "FAILED": "#f47230", "CANCELLED": "#00b894",
               "PREEMPTED": "#f2a600"}
TRIAL_MIN = 5


def load_acme() -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in sorted((NORM / "acme_trace").glob("*.csv"))],
                   ignore_index=True)
    df["state"] = df["state"].replace("NODE_FAIL", "FAILED")
    df["runtime_min"] = df["train_runtime"] / 60
    df["gpu_h"] = df["train_runtime"] * df["total_gpus"] / 3600
    return df


def acme_stats(df: pd.DataFrame) -> None:
    print(f"\n== acme_trace: {len(df)} SFT jobs "
          f"({df['trace'].value_counts().to_dict()}), "
          f"{df['submit_time'].min()[:10]} to {df['submit_time'].max()[:10]} ==")
    g = df.groupby("state")
    t = pd.DataFrame({
        "jobs": g.size(),
        "job_share": g.size() / len(df),
        "median_runtime_min": g["runtime_min"].median(),
        "p90_runtime_min": g["runtime_min"].quantile(0.9),
        "median_gpus": g["total_gpus"].median(),
        "gpu_h_share": g["gpu_h"].sum() / df["gpu_h"].sum(),
    }).reindex(STATE_ORDER)
    print(t.round(3).to_string())

    f = df[df["state"] == "FAILED"]
    print("\nFailed jobs ending within N minutes (share of failures):")
    for m in (1, 2, TRIAL_MIN, 10, 30, 60):
        print(f"  <= {m:2d} min: {(f['runtime_min'] <= m).mean():.3f}")
    early = f["runtime_min"] <= TRIAL_MIN
    late_h = f.loc[~early, "gpu_h"].sum()
    print(f"Failed GPU-hours from the {(~early).sum()} failures that run > {TRIAL_MIN} min: "
          f"{late_h / f['gpu_h'].sum():.3f} of failed GPU-h, {late_h / df['gpu_h'].sum():.3f} of all")
    over_1h = f["runtime_min"] > 60
    print(f"Failures running > 1 h: {over_1h.mean():.4f} of failures, "
          f"{f.loc[over_1h, 'gpu_h'].sum() / f['gpu_h'].sum():.3f} of failed GPU-h")
    # Cost of a TRIAL_MIN trial for every job: GPU-hours spent in the first minutes.
    trial_h = (np.minimum(df["runtime_min"], TRIAL_MIN) / 60 * df["total_gpus"]).sum()
    print(f"A {TRIAL_MIN}-min trial covers {trial_h / df['gpu_h'].sum():.3f} of all GPU-h")

    size = pd.cut(df["total_gpus"], [0, 1, 8, 64, np.inf], labels=["1", "2-8", "9-64", ">64"])
    print("\nBy job size (GPUs): failure ratio, median failed runtime (min)")
    for s, sd in df.groupby(size, observed=True):
        sf = sd[sd["state"] == "FAILED"]
        print(f"  {s:>5s}: n={len(sd):6d} fail={len(sf) / len(sd):.3f} "
              f"median_fail_min={sf['runtime_min'].median():.2f}")


def plot_acme_failures(df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4), dpi=150,
                                   gridspec_kw={"width_ratios": [1.5, 1]})
    for st in STATE_ORDER:
        x = np.sort(df.loc[df["state"] == st, "runtime_min"].clip(lower=1 / 60))
        y = np.arange(1, len(x) + 1) / len(x)
        med = np.median(x)
        ax1.step(x, y, where="post", color=STATE_COLOR[st], linewidth=2,
                 label=f"{STATE_LABEL[st]} (n={len(x):,}, median {med:.1f} min)")
    ax1.axvline(TRIAL_MIN, color=TEXT2, linewidth=1, linestyle="--")
    frac = (df.loc[df["state"] == "FAILED", "runtime_min"] <= TRIAL_MIN).mean()
    ax1.text(TRIAL_MIN * 1.15, 0.05, f"{TRIAL_MIN} min: {frac:.0%} of\nfailures have ended",
             fontsize=8.5, color=TEXT)
    ax1.set_xscale("log")
    ax1.set_xlim(1 / 60, 60 * 24 * 7)
    ax1.set_xticks([1 / 60, 1, 10, 60, 60 * 24, 60 * 24 * 7],
                   ["1 s", "1 min", "10 min", "1 h", "1 d", "1 wk"])
    ax1.set_ylim(0, 1.01)
    ax1.set_ylabel("Share of jobs (CDF)", color=TEXT2, fontsize=9)
    ax1.set_xlabel("Job runtime (log)", color=TEXT2, fontsize=9)
    ax1.set_title("Runtime by final state: failed jobs die early", loc="left",
                  fontsize=10.5, color=TEXT)
    style(ax1)
    ax1.grid(axis="x", color=GRID, linewidth=0.5)
    ax1.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.42))

    jobs = df["state"].value_counts(normalize=True)
    gpuh = df.groupby("state")["gpu_h"].sum() / df["gpu_h"].sum()
    for row, (name, share) in enumerate([("Jobs", jobs), ("GPU-hours", gpuh)]):
        left = 0.0
        for st in STATE_ORDER:
            w = share.get(st, 0)
            ax2.barh(row, w, left=left, height=0.55, color=STATE_COLOR[st],
                     edgecolor="white", linewidth=2, label=STATE_LABEL[st] if row == 0 else None)
            if w >= 0.05:
                ax2.text(left + w / 2, row, f"{w:.0%}", ha="center", va="center",
                         fontsize=8.5, color="white")
            left += w
    ax2.set_yticks([0, 1], ["Jobs", "GPU-hours"], color=TEXT)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1)
    ax2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax2.set_title("Share of jobs vs GPU-hours by final state", loc="left",
                  fontsize=10.5, color=TEXT)
    style(ax2)
    ax2.grid(axis="y", visible=False)
    ax2.grid(axis="x", color=GRID, linewidth=0.8)
    ax2.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(FIG / "acme_failures.png")
    plt.close(fig)


ACME_TZ = "Asia/Shanghai"  # raw ACME timestamps are +08:00; normalized ones are UTC
WORK_HOURS, NIGHT_HOURS = range(9, 19), range(0, 8)
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def add_local_time(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_datetime(df["submit_time"], utc=True).dt.tz_convert(ACME_TZ)
    return df.assign(hour=t.dt.hour, weekday=t.dt.day_of_week, date=t.dt.date)


def calendar_days(df: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.date_range(min(df["date"]), max(df["date"]), freq="D")


def users_per_slot(df: pd.DataFrame, key: str, n_slots: pd.Series) -> pd.Series:
    """Distinct (day, user) pairs submitting in each slot, per calendar day in that slot.

    Robust to bursts: one user submitting 5,000 jobs in an hour counts once."""
    return df.drop_duplicates(["date", "user", key]).groupby(key).size() / n_slots


def acme_arrival_stats(df: pd.DataFrame) -> None:
    df = add_local_time(df)
    days = calendar_days(df)
    n_days = len(days)
    per_wd = pd.Series(days.day_of_week).value_counts().sort_index()
    print(f"\n== acme_trace arrivals ({ACME_TZ}), {n_days} days, {df['user'].nunique()} users ==")

    daily = df.groupby("date").agg(jobs=("hour", "size"), gpu_h=("gpu_h", "sum"))
    daily = daily.reindex(days.date, fill_value=0)
    top = daily["jobs"].sort_values(ascending=False)
    print(f"Burstiness: median {daily['jobs'].median():.0f} jobs/day, max {top.iloc[0]}; "
          f"busiest 10% of days hold {top.head(n_days // 10).sum() / len(df):.2f} of jobs; "
          f"top user holds {df['user'].value_counts(normalize=True).iloc[0]:.2f}")

    jobs_h = df.groupby("hour").size() / n_days
    gpuh_h = df.groupby("hour")["gpu_h"].sum() / n_days
    users_h = users_per_slot(df, "hour", pd.Series(n_days, index=range(24)))
    print("\nPer hour of day, per day: jobs, GPU-hours, distinct submitting users")
    print(pd.DataFrame({"jobs": jobs_h, "gpu_h": gpuh_h, "users": users_h}).round(2).to_string())
    for name, s in (("jobs", jobs_h), ("GPU-h", gpuh_h), ("users", users_h)):
        work, night = s[list(WORK_HOURS)].mean(), s[list(NIGHT_HOURS)].mean()
        print(f"  {name:6s} busiest/quietest hour = {s.max() / s.min():5.1f}x "
              f"({s.idxmax():02d}h / {s.idxmin():02d}h); night (00-08h) vs work (09-19h): "
              f"{night / work - 1:+.0%}")

    wkend = pd.Series(pd.to_datetime(daily.index).day_of_week >= 5, index=daily.index)
    med = daily.groupby(wkend).median()
    print(f"\nMedian per day, weekday vs weekend: jobs {med.loc[False, 'jobs']:.0f} vs "
          f"{med.loc[True, 'jobs']:.0f} ({med.loc[True, 'jobs'] / med.loc[False, 'jobs'] - 1:+.0%}), "
          f"GPU-h {med.loc[False, 'gpu_h']:.0f} vs {med.loc[True, 'gpu_h']:.0f} "
          f"({med.loc[True, 'gpu_h'] / med.loc[False, 'gpu_h'] - 1:+.0%})")
    users_wd = users_per_slot(df, "weekday", per_wd)
    wd_users, we_users = users_wd[:5].mean(), users_wd[5:].mean()
    print("Distinct submitting users per day by weekday:",
          dict(zip(WEEKDAYS, users_wd.round(2))),
          f"weekend vs weekday {we_users / wd_users - 1:+.0%}")


def plot_acme_arrivals(df: pd.DataFrame) -> None:
    df = add_local_time(df)
    days = calendar_days(df)
    users_h = users_per_slot(df, "hour", pd.Series(len(days), index=range(24)))
    users_wd = users_per_slot(df, "weekday",
                              pd.Series(days.day_of_week).value_counts().sort_index())
    blue = "#257de0"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 3.8), dpi=150,
                                   gridspec_kw={"width_ratios": [2.4, 1]})
    ax1.axvspan(min(NIGHT_HOURS) - 0.5, max(NIGHT_HOURS) + 0.5, color="#f3f3f3", zorder=0)
    ax1.text(3.5, users_h.max() * 1.02, "night (00-08h)", ha="center", fontsize=8.5, color=TEXT2)
    ax1.bar(users_h.index, users_h.values, width=0.8, color=blue)
    ax1.set_xticks(range(0, 24, 2), [f"{h:02d}h" for h in range(0, 24, 2)])
    ax1.set_xlim(-0.6, 23.6)
    ax1.set_xlabel(f"Hour of day ({ACME_TZ}, local)", color=TEXT2, fontsize=9)
    ax1.set_ylabel("Users submitting, per day", color=TEXT2, fontsize=9)
    ax1.set_title(f"By hour of day: busiest/quietest = {users_h.max() / users_h.min():.0f}x",
                  loc="left", fontsize=10.5, color=TEXT)
    ax2.bar(range(7), users_wd.values, width=0.7,
            color=[blue] * 5 + ["#84b9f3"] * 2)
    ax2.set_xticks(range(7), WEEKDAYS)
    drop = users_wd[5:].mean() / users_wd[:5].mean() - 1
    ax2.set_title(f"By weekday: weekend {drop:+.0%}", loc="left", fontsize=10.5, color=TEXT)
    for ax in (ax1, ax2):
        style(ax)
    ax2.set_ylabel("Users submitting, per day", color=TEXT2, fontsize=9)
    fig.suptitle("ACME SFT submissions follow a daily and weekly cycle "
                 "(distinct users submitting, so one user's burst counts once)",
                 x=0.01, ha="left", fontsize=10, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIG / "acme_arrivals.png")
    plt.close(fig)


# MLPerf: GPU architecture generation, per vendor. Adjacent generations are the
# hardware comparison; SKUs within a generation (H100/H200/GH200) are peers.
GPU_GEN = {
    "A100-80GB": ("NVIDIA", 0), "H100-SXM": ("NVIDIA", 1), "H200 SXM": ("NVIDIA", 1),
    "H200-NVL": ("NVIDIA", 1), "GH200": ("NVIDIA", 1), "B200": ("NVIDIA", 2),
    "GB200": ("NVIDIA", 2), "B300": ("NVIDIA", 3), "GB300": ("NVIDIA", 3), "Rubin": ("NVIDIA", 4),
    "MI300X": ("AMD", 0), "MI325X": ("AMD", 0), "MI350X": ("AMD", 1), "MI355X": ("AMD", 1),
}
SUB_KEYS = ["round", "company", "system_name", "gpu_model", "total_gpus"]
TRAJ_GPUS = ["H100-SXM", "H200 SXM", "B200", "B300", "Rubin", "MI300X", "MI355X"]
TRAJ_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]


def load_mlperf() -> pd.DataFrame:
    """One row per submission: median time-to-train over its ~10 runs.

    The same result set (identical run times) is sometimes resubmitted in a
    later round or under a second system name; only its first appearance is kept."""
    frames = []
    for p in sorted((NORM / "mlperf").glob("*.csv")):
        frames.append(pd.read_csv(p).assign(round=p.stem.split("_v")[1].split("_")[0]))
    df = pd.concat(frames, ignore_index=True)
    df = df[df["is_valid"]]
    sub = df.groupby(SUB_KEYS).agg(
        t=("train_runtime", "median"),
        sig=("train_runtime", lambda s: tuple(sorted(s.round(3))))).reset_index()
    sub["round_i"] = sub["round"].map({r: i for i, r in enumerate(sorted(sub["round"].unique(), key=float))})
    sub = sub.sort_values(["round_i", "company", "system_name"])
    sub["repeat"] = sub.duplicated("sig")
    return sub


def best_per(sub: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return sub.groupby(["round", "round_i"] + keys)["t"].min().reset_index()


def sw_speedups(sub: pd.DataFrame, keys: list[str], step: int) -> pd.Series:
    """Speedup of the same config from round i to round i+step (software only)."""
    b = best_per(sub, keys)
    m = b.merge(b, on=keys, suffixes=("_a", "_b"))
    m = m[m["round_i_b"] - m["round_i_a"] == step]
    return m["t_a"] / m["t_b"]


def hw_speedups(sub: pd.DataFrame) -> pd.DataFrame:
    """Speedup of the next GPU generation over the previous one, same round and GPU count."""
    b = best_per(sub, ["gpu_model", "total_gpus"])
    b = b[b["gpu_model"].isin(GPU_GEN)]
    b["vendor"] = b["gpu_model"].map(lambda g: GPU_GEN[g][0])
    b["gen"] = b["gpu_model"].map(lambda g: GPU_GEN[g][1])
    m = b.merge(b, on=["round", "round_i", "total_gpus", "vendor"], suffixes=("_old", "_new"))
    m = m[m["gen_new"] == m["gen_old"] + 1]
    return m.assign(speedup=m["t_old"] / m["t_new"])


def mlperf_stats(sub: pd.DataFrame) -> None:
    rep = sub["repeat"]
    print(f"\n== mlperf: {len(sub)} submissions, rounds {', '.join(sorted(sub['round'].unique(), key=float))} ==")
    print(f"Repeated result sets (identical run times as an earlier submission): {rep.sum()} "
          f"(same system resubmitted in a later round: "
          f"{(rep & sub.duplicated(['company', 'system_name', 'gpu_model', 'total_gpus', 'sig'])).sum()})")
    u = sub[~rep]

    def summ(s: pd.Series) -> str:
        return (f"n={len(s):3d} median={s.median():.2f}x IQR={s.quantile(0.25):.2f}-"
                f"{s.quantile(0.75):.2f}x share>1.05x={(s > 1.05).mean():.2f}")

    print("\nSoftware only (same GPU model and total GPUs, best submission per round):")
    for step, label in ((1, "next round (~6 mo)"), (2, "two rounds (~1 yr)")):
        print(f"  {label:20s} {summ(sw_speedups(u, ['gpu_model', 'total_gpus'], step))}")
        print(f"  {label:20s} same submitter: "
              f"{summ(sw_speedups(u, ['company', 'gpu_model', 'total_gpus'], step))}")
    with_rep = sw_speedups(sub, ["gpu_model", "total_gpus"], 1)
    print(f"  next round, repeats NOT removed:  {summ(with_rep)}")

    b = best_per(u, ["gpu_model", "total_gpus"])
    first = u.groupby("gpu_model")["round_i"].min()
    m = b.merge(b, on=["gpu_model", "total_gpus"], suffixes=("_a", "_b"))
    m = m[m["round_i_b"] - m["round_i_a"] == 1]
    m = m.assign(age=m["round_i_a"] - m["gpu_model"].map(first), speedup=m["t_a"] / m["t_b"])
    print("  next round, by GPU age (rounds since the GPU's first submission on this benchmark):")
    print(f"    first -> second round: {summ(m.loc[m['age'] == 0, 'speedup'])}")
    print(f"    later rounds:          {summ(m.loc[m['age'] > 0, 'speedup'])}")

    hw = hw_speedups(u)
    print(f"\nHardware (next generation, same round and total GPUs): {summ(hw['speedup'])}")
    print(hw.groupby(["vendor", "gen_old"])["speedup"].agg(["median", "count"]).round(2).to_string())


def plot_mlperf_sw_vs_hw(sub: pd.DataFrame) -> None:
    u = sub[~sub["repeat"]]
    groups = [
        ("Software\nnext round (~6 mo)", sw_speedups(u, ["gpu_model", "total_gpus"], 1)),
        ("Software\ntwo rounds (~1 yr)", sw_speedups(u, ["gpu_model", "total_gpus"], 2)),
        ("Hardware\nnext GPU generation", hw_speedups(u)["speedup"]),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.3), dpi=150,
                                   gridspec_kw={"width_ratios": [1, 1.3]})
    rng = np.random.default_rng(0)
    colors = ["#84b9f3", "#84b9f3", "#f47230"]
    for i, (label, s) in enumerate(groups):
        x = i + rng.uniform(-0.18, 0.18, len(s))
        ax1.scatter(x, s, s=16, color=colors[i], edgecolor="white", linewidth=0.5, zorder=3)
        med = s.median()
        ax1.hlines(med, i - 0.3, i + 0.3, color=TEXT, linewidth=2, zorder=4)
        ax1.text(i + 0.33, med, f"{med:.2f}x", va="center", fontsize=9, color=TEXT)
    ax1.axhline(1, color=TEXT2, linewidth=0.8, linestyle="--")
    ax1.set_yscale("log")
    ax1.set_yticks([0.8, 1, 1.5, 2, 3, 5, 10, 15], ["0.8x", "1x", "1.5x", "2x", "3x", "5x", "10x", "15x"])
    ax1.minorticks_off()
    ax1.set_xticks(range(3), [g[0] for g in groups], color=TEXT, fontsize=8.5)
    ax1.set_xlim(-0.5, 2.8)
    ax1.set_ylabel("Speedup in time-to-train (log)", color=TEXT2, fontsize=9)
    ax1.set_title("Each dot = one matched pair, bar = median", loc="left", fontsize=10.5, color=TEXT)
    style(ax1)

    b = best_per(u, ["gpu_model", "total_gpus"])
    b = b[b["total_gpus"] == 8]
    rounds = sorted(sub["round"].unique(), key=float)
    for g, c in zip(TRAJ_GPUS, TRAJ_COLORS):
        s = b[b["gpu_model"] == g].sort_values("round_i")
        if s.empty:
            continue
        ax2.plot(s["round_i"], s["t"] / 60, color=c, linewidth=2, marker="o", markersize=5, zorder=3)
        nudge = {"B200": 1.07, "B300": 0.9}.get(g, 1.0)
        ax2.text(s["round_i"].iloc[-1] + 0.12, s["t"].iloc[-1] / 60 * nudge, g, va="center",
                 fontsize=8, color=TEXT)
    ax2.set_yscale("log")
    ax2.set_yticks([2, 3, 5, 10, 20, 30], ["2", "3", "5", "10", "20", "30"])
    ax2.minorticks_off()
    ax2.set_xticks(range(len(rounds)), [f"v{r}" for r in rounds])
    ax2.set_xlim(-0.3, len(rounds) - 0.2)
    ax2.set_ylabel("Best time-to-train, 8 GPUs (min, log)", color=TEXT2, fontsize=9)
    ax2.set_xlabel("MLPerf Training round", color=TEXT2, fontsize=9)
    ax2.set_title("Each GPU improves slowly; each new GPU starts far lower", loc="left", fontsize=10.5, color=TEXT)
    style(ax2)
    fig.suptitle("MLPerf Llama 2 70B LoRA: software gains between rounds vs hardware gains between "
                 "GPU generations", x=0.01, ha="left", fontsize=10, color=TEXT2)
    fig.tight_layout()
    fig.savefig(FIG / "mlperf_sw_vs_hw.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(exist_ok=True)
    power = load_power()
    power_stats(power)
    plot_power_by_gpu_method(power)
    plot_power_vs_size(power)
    acme = load_acme()
    acme_stats(acme)
    plot_acme_failures(acme)
    acme_arrival_stats(acme)
    plot_acme_arrivals(acme)
    mlperf = load_mlperf()
    mlperf_stats(mlperf)
    plot_mlperf_sw_vs_hw(mlperf)
    print(f"\nFigures written to {FIG.relative_to(HERE)}/")


if __name__ == "__main__":
    main()
