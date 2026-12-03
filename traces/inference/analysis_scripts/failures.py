#!/usr/bin/env python3
"""Failed and cancelled requests -> analysis_results/failures/ (only traces with a status: GitHub Copilot and Swiss AI)"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BLUE, ORANGE, Report, has, load, num, pct, seconds, traces

TOP_MODELS = 12
MIN_REQUESTS = 100  # per time bin


def analyze(trace, df):
    row = {"trace": trace["trace_id"], "requests": len(df)}
    missing = df["num_input_tokens"].isna() | df["num_output_tokens"].isna()
    for status in ("ok", "error", "cancelled", "unknown"):
        m = df["status"] == status
        row[f"{status}_requests"], row[f"{status}_share"] = int(m.sum()), m.mean()
        row[f"{status}_latency_median_s"] = df["latency_s"][m].median()
        row[f"{status}_without_token_counts"] = missing[m].mean() if m.any() else np.nan
    return row


def by_group(trace, df, column):
    g = df.groupby(column, observed=True)["status"]
    out = pd.DataFrame({"requests": g.size(), "errors": g.agg(lambda s: (s == "error").sum()),
                        "cancelled": g.agg(lambda s: (s == "cancelled").sum())}).sort_values("requests", ascending=False)
    out["error_rate"], out["cancelled_rate"] = out["errors"] / out["requests"], out["cancelled"] / out["requests"]
    out["share_of_all_errors"] = out["errors"] / max((df["status"] == "error").sum(), 1)
    out.insert(0, "trace", trace["trace_id"])
    return out.rename_axis(column).reset_index()


def sessions(trace, df):
    """How errors are spread over the sessions."""
    bad = (df["status"] == "error").groupby(df["session_id"]).agg(["sum", "size"])
    hit = bad[bad["sum"] > 0]
    top = hit["sum"].sort_values(ascending=False)
    return {"trace": trace["trace_id"], "sessions": len(bad), "sessions_with_error": len(hit) / len(bad),
            "errors_per_affected_session_median": hit["sum"].median(), "sessions_only_errors": (bad["sum"] == bad["size"]).mean(),
            "errors_in_worst_1pct_of_sessions": top.iloc[:max(1, len(bad) // 100)].sum() / max(top.sum(), 1)}


def over_time(traces_data):
    fig, axes = plt.subplots(len(traces_data), 1, figsize=(9, 2.7 * len(traces_data)), squeeze=False)
    for ax, (trace, df) in zip(axes[:, 0], traces_data):
        days = df["arrival_s"].max() / 86400
        step, label = (3600, "hour") if days < 30 else (7 * 86400, "week")
        slot = (df["arrival_s"] // step).astype(int)
        start = pd.Timestamp(trace["start_time_utc"])
        size = slot.value_counts().sort_index()
        size = size.reindex(range(size.index.max() + 1), fill_value=0)
        for status, color in (("error", BLUE), ("cancelled", ORANGE)):
            if not (df["status"] == status).any():
                continue
            rate = slot[df["status"] == status].value_counts().reindex(size.index, fill_value=0) / size
            ax.plot(start + pd.to_timedelta(size.index * step, unit="s"), rate.where(size >= MIN_REQUESTS), color=color, label=status,
                    marker="o" if label == "week" else None, markersize=4)
        ax.set(title=f"{trace['trace_id']}, {'errors ' if len(ax.lines) == 1 else ''}per {label}", ylim=(0, None))
        ax.yaxis.set_major_formatter(lambda x, _: f"{x * 100:g}%")
        ax.grid(axis="x", visible=False)
        if len(ax.lines) > 1:
            ax.legend(loc="upper right", ncols=2)
    return fig


def model_chart(tables):
    fig, axes = plt.subplots(1, len(tables), figsize=(5.4 * len(tables), 0.32 * TOP_MODELS + 1), squeeze=False)
    for ax, (trace, table) in zip(axes[0], tables):
        top = table.head(TOP_MODELS).iloc[::-1]
        names = [m.removeprefix(trace["source_id"] + "/") for m in top["model_id"]]
        ax.barh(names, top["error_rate"], color=BLUE, height=0.62)
        limit = max(top["error_rate"].max() * 1.18, 0.001)
        for y, rate in enumerate(top["error_rate"]):
            ax.text(rate + limit * 0.01, y, pct(rate), va="center", fontsize=8)
        ax.set(title=trace["trace_id"], xlim=(0, limit), xticks=[])
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
    return fig


def main():
    report = Report("failures", "Failures", """
`error`: the request failed. `cancelled`: the user stopped it (only GitHub Copilot logs this); it does not count as an error.
The raw values behind each status are in `status_mapping` in `parsed_data/metadata/traces.json`.
""")
    found, rest = [], []
    for t in traces():
        found.append(t) if has(t, "status") else rest.append(t["trace_id"])
    rows, models, initiators, per_session, timed = [], [], [], [], []
    for trace in found:
        df = load(trace, ["status", "latency_s", "num_input_tokens", "num_output_tokens", "model_id", "initiator", "session_id",
                          "arrival_s"])
        rows.append(analyze(trace, df))
        if rows[-1]["error_requests"] + rows[-1]["cancelled_requests"] == 0:
            continue
        timed.append((trace, df[["arrival_s", "status"]]))
        if has(trace, "model_id"):
            models.append((trace, by_group(trace, df, "model_id")))
        if has(trace, "initiator"):
            initiators.append(by_group(trace, df, "initiator"))
        if has(trace, "session_id"):
            per_session.append(sessions(trace, df))
    if not found:
        report.text("No trace with a status is present.")
        return report.write()
    report.table(pd.DataFrame(rows), "failures", "Failures per trace", {
        "trace": ("Trace", None), "requests": ("Requests", num), "error_requests": ("Errors", num), "error_share": ("Error rate", pct),
        "cancelled_share": ("Cancelled", pct), "ok_latency_median_s": ("Median latency, ok (s)", seconds),
        "error_latency_median_s": ("error (s)", seconds), "cancelled_latency_median_s": ("cancelled (s)", seconds),
        "error_without_token_counts": ("Errors without token counts", pct), "ok_without_token_counts": ("ok without token counts", pct)})
    report.text(f"No status in the source, so no failure statistics: {', '.join(rest)}.")
    if timed:
        report.chart(over_time(timed), "failures_over_time",
                     f"Share of the requests that failed or were cancelled (gaps: fewer than {MIN_REQUESTS} requests)")
    rates = {"requests": ("Requests", num), "errors": ("Errors", num), "error_rate": ("Error rate", pct),
             "cancelled_rate": ("Cancelled", pct), "share_of_all_errors": ("Share of all errors", pct)}
    if models:
        report.chart(model_chart(models), "failures_by_model", f"Error rate of the {TOP_MODELS} most used models (most used at the top)")
        for trace, table in models:
            table.to_csv(report.dir / f"failures_by_model_{trace['source_id']}.csv", index=False, float_format="%.6g")
        shown = pd.concat([m.nlargest(5, "errors") for _, m in models])
        report.table(shown, "failures_top_models", "The 5 models with the most errors in each trace",
                     {"trace": ("Trace", None), "model_id": ("Model", None), **rates})
        report.text("Every model: " + ", ".join(f"[failures_by_model_{t['source_id']}.csv](failures_by_model_{t['source_id']}.csv)"
                                                 for t, _ in models))
    if initiators:
        report.table(pd.concat(initiators), "failures_by_initiator", "By initiator of the call",
                     {"trace": ("Trace", None), "initiator": ("Initiator", None), **rates})
    if per_session:
        report.table(pd.DataFrame(per_session), "failures_by_session", "Errors per session", {
            "trace": ("Trace", None), "sessions": ("Sessions", num), "sessions_with_error": ("Sessions with an error", pct),
            "errors_per_affected_session_median": ("Errors per affected session, median", num),
            "sessions_only_errors": ("Sessions with only errors", pct),
            "errors_in_worst_1pct_of_sessions": ("Errors in the worst 1 % of the sessions", pct)})
    report.write()


if __name__ == "__main__":
    main()
