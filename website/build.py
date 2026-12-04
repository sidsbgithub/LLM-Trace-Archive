"""Build the LLM Trace Archive website into docs/, the folder GitHub Pages serves.

    python website/build.py                       # everything, graphs included (about a minute)
    python website/build.py --keep-graphs         # reuse the graphs of the last build
    python website/build.py --copy-data           # copy the parquet files into docs/data/ instead of linking them
    python website/build.py --out DIR             # build somewhere else
    python -m http.server 8000 -d docs            # view it

The download links point to the parquet files in the GitHub repository, so the site holds no copy of the data.

Reads traces/inference (parquet files, metadata, analysis and Kavier results), traces/fine-tuning (unified parquet
files) and the Kavier fork in external/kavier. Pages are Jinja2 templates, graphs are drawn with matplotlib.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
from jinja2 import Environment, FileSystemLoader, Undefined, select_autoescape

import archive
import plots
import texts

WEB = Path(__file__).resolve().parent
DIST = WEB.parent / "docs"  # GitHub Pages: Settings > Pages > Deploy from a branch > main, /docs
EXAMPLE = WEB / "data" / "copilot_example.json"
FT_EXAMPLE = WEB / "data" / "ft_example.json"

# Duration of traces whose parquet file is not in the repository, as their description states it.
PERIODS = {
    "ghcp-2026/coding-agent": ("1 week", 7 * 86400, "The published week, 2026-06-01 to 2026-06-07."),
    "swissai/all": ("Jul 2024 to Oct 2025", 457 * 86400, "July 2024 to October 2025, as the trace description says."),
}
COMPARE_DEFAULT = ["azure-2023/conv", "qwen-bailian/to-c", "servegen/offline-d"]  # together they have every metric
COMPARE_METRICS = [  # key, title, x label, y label, sentence
    ("input", "Input tokens CDF", "Input tokens", "CDF of requests", "Prompt size per request, history included."),
    ("output", "Output tokens CDF", "Output tokens", "CDF of requests", "Tokens the model generated per request."),
    ("gaps", "Inter-arrival time CDF", "Time between consecutive requests (s)", "CDF of requests",
     "Time between two consecutive requests. Requests that arrive together make a line start above zero."),
    ("latency", "Latency CDF", "Latency (s)", "CDF of requests", "End-to-end time per request."),
    ("sessions", "Requests per session CDF", "Requests per session", "CDF of sessions",
     "Requests in one session (conversation or agent run)."),
]


# ---------------------------------------------------------------- formatting

def fmt(v, digits=None):
    """Numbers for tables: thousands separators, few decimals, '-' for missing."""
    if isinstance(v, Undefined):
        return "-"
    if v is None or isinstance(v, str):
        return "-" if v is None else v
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    v = float(v)
    if not np.isfinite(v):
        return "-"
    if digits is not None:
        return f"{v:,.{digits}f}"
    a = abs(v)
    if v.is_integer() and a >= 1:
        return f"{int(v):,}"
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 100:
        return f"{v:,.1f}"
    if a >= 1:
        return f"{v:.2f}"
    if a == 0:
        return "0"
    return f"{v:.3f}" if a >= 0.01 else f"{v:.2g}"


def pct(v, digits=1):
    return "-" if v is None or isinstance(v, Undefined) else f"{v * 100:.{digits}f}%"


def dur(s):
    if s is None:
        return "-"
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.0f} min"
    if s < 2 * 86400:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} d"


def size(b):
    return "-" if b is None else f"{b / 1e6:.1f} MB" if b >= 1e5 else f"{b / 1e3:.0f} kB"


def share_label(share):
    """Percentage in a partly filled cell; never rounded to 0 or 100, which mean 'no row' and 'every row'."""
    if not share or share >= 1:
        return ""
    p = share * 100
    return "<1" if p < 1 else ">99" if p > 99 else f"{p:.0f}"


def share_pct(share):
    return "100%" if share >= 1 else "0%" if not share else share_label(share) + "%"


def filled(v) -> bool:
    """A value worth showing: not missing, not NaN, not an empty string or a dash."""
    if isinstance(v, (list, tuple, dict, set)):
        return bool(v)
    return fmt(v) not in ("-", "")


def _field(row, key):
    return row.get(key) if isinstance(row, dict) else getattr(row, key, None)


def table_view(rows, cols):
    """Columns (key, header, kind[, default]) that have a value in some row, and the rows that have a value in some
    column other than a text column. Empty columns and rows are left out of the page."""
    cols = [tuple(c) + (None,) * (4 - len(c)) for c in cols]
    keep = [c for c in cols if c[3] or any(filled(_field(r, c[0])) for r in rows)]
    values = [c[0] for c in keep if c[2] != "text"]
    return keep, [r for r in rows if not values or any(filled(_field(r, k)) for k in values)]


def cell(v, kind):
    if kind == "text":
        return v
    if kind in ("pct", "pct2"):
        return pct(v, 2 if kind == "pct2" else 1)
    return fmt(v) + ("x" if kind == "x" else "")


def fill_style(share):
    """Background of a fill cell: grey when empty, brand blue with the share as opacity."""
    if not share:
        return "background:#eeeeee"
    return f"background:rgba(2,128,201,{0.15 + 0.85 * share:.2f});color:{'#fff' if share > 0.55 else '#222'}"


def blob(path: str) -> str:
    return texts.BLOB + path


# ---------------------------------------------------------------- graphs

class Graphs:
    """Draws a graph unless --keep-graphs is set and the file exists."""

    def __init__(self, keep: bool):
        self.keep, self.drawn = keep, 0

    def make(self, file: str, draw) -> str:
        path = DIST / file
        if not (self.keep and path.exists()):
            draw(path)
            self.drawn += 1
        return file


def image_bins(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    edges = [(0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 4, "4"), (5, 9, "5-9"), (10, 99, "10-99"),
             (100, np.inf, "100+")]
    labels, counts = [], []
    for lo, hi, label in edges:
        n = int(((v >= lo) & (v <= hi)).sum())
        if n:
            labels.append(label)
            counts.append(n)
    return labels, counts


def arrival_text(noun: str, verb: str, times) -> str:
    """Caption of the arrival graph, naming the granularities the trace is long enough for."""
    names = [f"{name}s" for _, name in plots.arrival_units(times)]
    head = f"The {noun} arrival graph depicts how many {noun}s arrive over time."
    tail = f"the vertical axis depicts the number of {noun}s {verb}."
    if len(names) == 1:
        return f"{head} The horizontal axis is in {names[0]}; {tail}"
    listed = ", ".join(names[:-1]) + " and " + names[-1]
    return f"{head} The figure has one sub-plot per granularity of the horizontal axis: {listed}; {tail}"


def inference_graphs(t: dict, df, g: Graphs) -> list[dict]:
    out = []

    def add(key, title, text, draw, wide=False):
        file = g.make(f"graphs/{t['slug']}/{key}.png", draw)
        out.append({"file": file, "title": title, "text": text, "alt": f"{title} for the {t['trace_id']} trace.",
                    "wide": wide})

    if "arrival_s" in df:
        arrival = df["arrival_s"].dropna().to_numpy()
        if plots.arrival_units(arrival):
            add("arrival", "Request arrival graph", arrival_text("request", "arriving", arrival),
                lambda p: plots.arrival_grid(arrival, p, "Requests"), wide=True)
        add("arrival_cdf", "Request arrival CDF",
            "The figure below shows the CDF of request arrivals. The horizontal axis depicts the time since the start "
            "of the trace, the vertical axis the share of requests that had arrived by then.",
            lambda p: plots.cdf(arrival, p, "Time since the start of the trace (s)", "CDF of requests", log=False))
        gaps = np.diff(np.sort(arrival))
        zero = float((gaps == 0).mean()) if len(gaps) else 0
        add("gaps_cdf", "Inter-arrival time CDF",
            "The figure below shows the CDF of the time between two consecutive requests. The horizontal axis depicts "
            "that time in seconds, the vertical axis the share of requests."
            + (f" {zero:.0%} of the requests arrive at the same time as the one before, so the line starts there."
               if zero >= 0.01 else ""),
            lambda p: plots.cdf(gaps, p, "Time between consecutive requests (s)", "CDF of requests"))
        if t.get("start_time_utc") and arrival.max() - arrival.min() >= 2 * 86400:
            add("hours", "Requests per hour of the day",
                "The figure below shows how many requests arrive in each hour of the day (UTC), all days of the trace "
                "together.",
                lambda p: plots.hour_of_day(arrival, t["start_time_utc"], p, "Requests"))
    add("input_cdf", "Input tokens CDF",
        "The figure below shows the CDF of the prompt size, history included. The horizontal axis depicts the number "
        "of input tokens, the vertical axis the share of requests.",
        lambda p: plots.cdf(df["num_input_tokens"], p, "Input tokens", "CDF of requests"))
    add("output_cdf", "Output tokens CDF",
        "The figure below shows the CDF of the answer size. The horizontal axis depicts the number of output tokens, "
        "the vertical axis the share of requests.",
        lambda p: plots.cdf(df["num_output_tokens"], p, "Output tokens", "CDF of requests"))
    add("tokens", "Input and output tokens",
        "Each cell counts the requests with that combination of input and output tokens. Both axes are logarithmic; "
        "requests with 0 tokens are drawn at 1.",
        lambda p: plots.token_heatmap(df["num_input_tokens"], df["num_output_tokens"], p))
    if "latency_s" in df:
        add("latency_cdf", "Request latency CDF",
            "The figure below shows the CDF of the end-to-end latency. The horizontal axis depicts the latency in "
            "seconds, the vertical axis the share of requests.",
            lambda p: plots.cdf(df["latency_s"], p, "Latency (s)", "CDF of requests"))
    if "session_id" in df:
        per = df["session_id"].dropna().value_counts().to_numpy()
        add("sessions", "Requests per session CDF",
            "The figure below shows the CDF of the number of requests per session. The horizontal axis depicts the "
            "requests in a session, the vertical axis the share of sessions.",
            lambda p: plots.cdf(per, p, "Requests per session", "CDF of sessions"))
    if "image_count" in df:
        labels, counts = image_bins(df["image_count"])
        add("images", "Images per request",
            "The figure below shows how many requests carry each number of images.",
            lambda p: plots.bars(labels, counts, p, "Images in the request", "# Requests"))
    if "input_type" in df:
        types = df["input_type"].value_counts()
        add("types", "Request types",
            "The figure below shows how many requests the source logged with each request type.",
            lambda p: plots.bars(types.index, types.to_numpy(), p, "Request type", "# Requests",
                                 horizontal=len(types) > 5))
    return out


COMPARE_POINTS = 240  # steps per CDF on the compare page, drawn in the browser


def compare_points(df) -> dict:
    """CDF points per metric for the compare page: x to four significant digits, y to four decimals."""
    vals = {"input": df["num_input_tokens"], "output": df["num_output_tokens"]}
    if "arrival_s" in df:
        vals["gaps"] = np.diff(np.sort(df["arrival_s"].dropna().to_numpy()))
    if "latency_s" in df:
        vals["latency"] = df["latency_s"]
    if "session_id" in df:
        vals["sessions"] = df["session_id"].dropna().value_counts().to_numpy()
    out = {}
    for key, v in vals.items():
        pts = plots.ecdf(v, points=COMPARE_POINTS)
        if pts is not None:
            out[key] = [[float(f"{x:.4g}") for x in pts[0]], [round(float(y), 4) for y in pts[1]]]
    return out


def finetuning_graphs(f: dict, g: Graphs) -> list[dict]:
    df, out, src = f["frame"], [], f["source_key"]

    def add(key, title, text, draw, wide=False):
        file = g.make(f"graphs/{f['slug']}/{key}.png", draw)
        out.append({"file": file, "title": title, "text": text, "alt": f"{title} for the {f['title']} trace.",
                    "wide": wide})

    def has(col):
        return col in df and df[col].notna().any()

    if has("scheduling.submit_time"):
        sub = df["scheduling.submit_time"].dropna()
        secs = (sub - sub.min()).dt.total_seconds().to_numpy()
        if plots.arrival_units(secs):
            add("arrival", "Job arrival graph", arrival_text("job", "submitted", secs),
                lambda p: plots.arrival_grid(secs, p, "Jobs"), wide=True)
    if has("execution.train_runtime"):
        rt = df["execution.train_runtime"].dropna().to_numpy()
        if src == "mlperf":
            add("runtime_cdf", "Time to train CDF",
                "The figure below shows the CDF of the time to train of the runs. The horizontal axis depicts the time "
                "in minutes, the vertical axis the share of runs.",
                lambda p: plots.cdf(rt / 60, p, "Time to train (minutes)", "CDF of runs"))
        else:
            add("runtime_cdf", "Job runtime CDF",
                "The figure below shows the CDF of the job run times. The horizontal axis depicts the run time in "
                "seconds, the vertical axis the share of jobs.",
                lambda p: plots.cdf(rt, p, "Run time (s)", "CDF of jobs"))
    if has("scheduling.queue_time"):
        q = df["scheduling.queue_time"].dropna().to_numpy()
        add("queue_cdf", "Queue time CDF",
            "The figure below shows the CDF of the time between submission and start. Jobs that start at once make the "
            "line start above zero.",
            lambda p: plots.cdf(q, p, "Queue time (s)", "CDF of jobs"))
    if has("workload.total_gpus"):
        c = df["workload.total_gpus"].dropna().astype(int).value_counts().sort_index()
        add("gpus", "GPUs per job", "The figure below shows how many jobs use each number of GPUs.",
            lambda p: plots.bars(c.index, c.to_numpy(), p, "GPUs", "# Jobs", horizontal=len(c) > 12))
    if f["states"] and len(f["states"]) > 1:
        st = f["states"]
        add("states", "Final state of the jobs", "The figure below shows how many jobs end in each state.",
            lambda p: plots.bars(list(st), list(st.values()), p, "Final state", "# Jobs"))
    if src == "mlperf":
        gm = df["workload.gpu_model"].value_counts()
        add("gpu_models", "Runs per GPU model", "The figure below shows how many runs use each GPU model.",
            lambda p: plots.bars(gm.index, gm.to_numpy(), p, "GPU model", "# Runs", horizontal=True))
        co = df["benchmark.company"].value_counts()
        add("companies", "Runs per submitter", "The figure below shows how many runs each organization submitted.",
            lambda p: plots.bars(co.index, co.to_numpy(), p, "Submitter", "# Runs", horizontal=True))
    if src == "power_trace":
        v = df[df["is_valid"]]
        methods = [m for m in ("full", "lora", "qlora") if (v["workload.method"] == m).any()]
        add("power_cdf", "Power per GPU CDF",
            "The figure below shows the CDF of the mean power per GPU of the valid runs, one line per fine-tuning "
            "method.",
            lambda p: plots.cdf_multi([(m, v.loc[v["workload.method"] == m, "power_per_gpu"].to_numpy())
                                       for m in methods], p, "Mean power per GPU (W)", "CDF of runs", log=False))
        gpus = list(v["workload.gpu_model"].value_counts().index)
        series = [(m, [v.loc[(v["workload.gpu_model"] == gm) & (v["workload.method"] == m), "power_per_gpu"].median()
                       if ((v["workload.gpu_model"] == gm) & (v["workload.method"] == m)).any() else None
                       for gm in gpus]) for m in methods]
        add("power_by_gpu", "Median power per GPU by GPU and method",
            "The figure below shows the median of the mean power per GPU of the valid runs, by GPU model and method.",
            lambda p: plots.grouped_medians(gpus, series, p, "GPU model", "Median power per GPU (W)"))
        e = df["energy.energy_wh"].dropna().to_numpy()
        add("energy_cdf", "Energy per run CDF",
            "The figure below shows the CDF of the energy of a run. The horizontal axis depicts watt-hours, the "
            "vertical axis the share of runs.",
            lambda p: plots.cdf(e, p, "Energy per run (Wh)", "CDF of runs"))
        gm = df["workload.gpu_model"].value_counts()
        add("gpu_models", "Runs per GPU model", "The figure below shows how many runs use each GPU model.",
            lambda p: plots.bars(gm.index, gm.to_numpy(), p, "GPU model", "# Runs"))
    return out


# ---------------------------------------------------------------- pages

def split_source(s: dict) -> list[dict]:
    """A source with several papers ('a (label); b (label)') -> one entry per paper."""
    def parts(text):
        return [p.strip() for p in (text or "").split(";")]

    def label_of(text):
        m = re.search(r"\(([^)]*)\)\s*$", text)
        return (re.sub(r"\s*\([^)]*\)\s*$", "", text), m.group(1)) if m else (text, None)

    papers, venues, links = parts(s["paper"]), parts(s["venue"]), parts(s["link"])
    out = []
    for i, paper in enumerate(papers):
        title, label = label_of(paper)
        venue = label_of(venues[min(i, len(venues) - 1)])[0]
        link = label_of(links[min(i, len(links) - 1)])[0]
        years = re.findall(r"(?:19|20)\d\d", venue)
        out.append({"title": title, "label": label, "venue": venue, "link": link,
                    "year": int(years[-1]) if years else None})
    return out


def publications(sources: list[dict], traces: list[dict], ft: list[dict]) -> list[tuple[int, list[dict]]]:
    items = []
    for s in sources:
        for p in split_source(s):
            label = p["label"] or ""
            used = [t for t in traces if t["source_id"] == s["source_id"] and t["row_count"] > 0
                    and (not label or t["name"].startswith(label.split(",")[0].strip()))]
            items.append({**p, "traces": [{"id": t["trace_id"], "page": t["slug"] + ".html"} for t in used]})
    for key, info in texts.FT_SOURCES.items():
        used = [f for f in ft if f["source_key"] == key]
        items.append({"title": info["paper"], "venue": info["venue"], "link": info["link"], "year": info["year"],
                      "traces": [{"id": f["title"], "page": f["slug"] + ".html"} for f in used]})
    years = sorted({i["year"] for i in items}, reverse=True)
    return [(y, [i for i in items if i["year"] == y]) for y in years]


def uml_objects() -> list[dict]:
    def keys(name):
        data = archive.read_json(archive.META / name)
        return list(data[0]) if data else []

    objs = [
        ("Source", "sources.json", keys("sources.json"), 20, 20, 170),
        ("Trace", "traces.json", keys("traces.json"), 255, 20, 190),
        ("Request", "<trace>.parquet", texts.COLUMNS, 510, 20, 200),
        ("Model", "models.json", keys("models.json"), 800, 20, 200),
        ("GPU", "gpus.json", keys("gpus.json"), 800, 232, 200),
    ]
    return [{"name": n, "file": f, "fields": fl, "x": x, "y": y, "w": w, "h": 30 + 14 * len(fl) + 6}
            for n, f, fl, x, y, w in objs]


def ft_uml(types: dict) -> list[dict]:
    """Boxes of the fine-tuning object diagram: Job in the middle, the required group and the optional ones around it."""
    layout = {"job": (330, 250, 220), "workload": (20, 20, 270), "training": (20, 200, 270),
              "benchmark": (20, 400, 270), "scheduling": (590, 20, 300), "execution": (590, 190, 300),
              "energy": (590, 400, 300)}
    boxes = []
    for key, title, required, _, fields in texts.FT_GROUPS:
        x, y, w = layout[key]
        names = [f"{f}: {types.get(f if key == 'job' else f'{key}.{f}', '?').split('[')[0]}" for f in fields]
        boxes.append({"key": key, "name": title, "required": required, "fields": names, "x": x, "y": y, "w": w,
                      "h": 36 + 14 * len(names) + 6})
    job = boxes[0]
    jy = job["y"] + job["h"] / 2
    for b in boxes[1:]:
        by = b["y"] + b["h"] / 2
        if b["x"] < job["x"]:
            jx, bx, mx = job["x"], b["x"] + b["w"], (job["x"] + b["x"] + b["w"]) / 2
            b["label_x"], b["anchor"] = bx + 6, "start"
        else:
            jx, bx, mx = job["x"] + job["w"], b["x"], (job["x"] + job["w"] + b["x"]) / 2
            b["label_x"], b["anchor"] = bx - 6, "end"
        b["path"] = f"M {jx} {jy} H {mx} V {by} H {bx}"
        b["label_y"] = by - 5
        b["mult"] = "1" if b["required"] == "required" else "0..1"
    job["diamonds"] = [(job["x"], jy, -1), (job["x"] + job["w"], jy, 1)]
    return boxes


def column_examples(traces: list[dict], example: dict, an: dict) -> dict:
    """A real value per column: from the Copilot worked example, else the first row of a local trace that has it."""
    out = {}
    for col, value in example["unified"].items():
        if value is not None:
            out[col] = (json.dumps(value), "ghcp-2026/coding-agent, the worked example below")
    out["request_index"] = ("0", "first row of every trace")
    for col in texts.COLUMNS:
        if col in out:
            continue
        for t in traces:
            if not t["local"] or t["column_fill"].get(col, 0) == 0:
                continue
            table = archive.pq.read_table(t["path"], columns=["request_index", col])
            values = table.column(col)
            idx = pc.index(pc.is_valid(values), True).as_py()
            v = values[idx].as_py()
            if isinstance(v, list):
                text = "[" + ", ".join(map(str, v[:4])) + (f", ... ({len(v)} IDs)]" if len(v) > 4 else "]")
            else:
                text = json.dumps(v)
            out[col] = (text, f"{t['trace_id']}, request_index {table.column('request_index')[idx].as_py()}")
            break
    med = (an["medians"].get("swissai/all") or {}).get("max_tokens_median")
    if "max_tokens" not in out and med is not None:
        out["max_tokens"] = (fmt(med), "median in swissai/all (analysis_results/medians)")
    for col in texts.COLUMNS:
        out.setdefault(col, ("null", "null in every trace"))
    return out


NO_TOKENS = re.compile(r"^([\d,]+) (?:calls|requests) (?:have no token counts|miss the input or output token count)")


def removed_data(traces: list[dict], shown: list[dict]) -> dict:
    """What the parsers dropped, and the rows that stay in the archive but not in the Kavier input."""
    whole = [{"id": t["trace_id"], "rows": t["rows_read"], "reason": "; ".join(t["rows_dropped"])}
             for t in traces if t["row_count"] == 0]
    rows = [{"id": t["trace_id"], "read": t["rows_read"], "dropped": n, "share": n / t["rows_read"], "reason": reason}
            for t in shown for reason, n in t["rows_dropped"].items() if n]
    no_tokens = []
    for t in shown:
        issue = next((i for i in t["known_issues"] if NO_TOKENS.match(i)), None)
        n = int(NO_TOKENS.match(issue).group(1).replace(",", "")) if issue else (
            t["row_count"] - t["kavier_rows"] if t.get("kavier_rows") is not None else 0)
        if n:
            no_tokens.append({"id": t["trace_id"], "page": t["slug"] + ".html", "rows": t["row_count"], "n": n,
                              "share": n / t["row_count"], "detail": issue or "Requests without both token counts."})
    return {"whole": whole, "rows": rows, "no_tokens": no_tokens}


def unified_rules() -> dict:
    """How parse_ghcp_2026.py fills each column of the worked example."""
    return {
        "trace_id": "<source>/<trace>",
        "request_index": "Arrival rank over the whole week. It needs all seven daily archives, so it is not computed here.",
        "num_input_tokens": "tokens.prompt",
        "num_output_tokens": "tokens.completion",
        "arrival_s": "timestamp minus the earliest timestamp of the week (2026-06-01T00:00:00Z), in seconds",
        "model_id": '"ghcp-2026/" + model',
        "session_id": "position of the session in the files of the week: line 2 of the first shard of the first day",
        "turn_id": "position of the turn in the session",
        "call_id": "position of the call in the turn",
        "initiator": "initiator_type",
        "num_cached_tokens": "tokens.cached",
        "status": "result: Success is ok, UserCancel is cancelled, Failure and UserFault are error",
        "latency_s": "duration_ms / 1000",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="output folder (default: docs/ at the repository root)")
    ap.add_argument("--copy-data", action="store_true", help="copy the parquet files into the site instead of linking "
                    "to them in the GitHub repository")
    ap.add_argument("--download-base", help="link the downloads to URL/<path> instead of the GitHub repository")
    ap.add_argument("--keep-graphs", action="store_true", help="reuse the graphs of the last build")
    args = ap.parse_args()

    global DIST
    if args.out:
        DIST = Path(args.out).resolve()
    DIST.mkdir(parents=True, exist_ok=True)
    # the build empties its output folder: never one that holds anything but an earlier build
    if any(DIST.iterdir()) and not (DIST / ".nojekyll").exists():
        sys.exit(f"{DIST} is not empty and is not an earlier build of the site; choose another folder with --out.")
    for child in DIST.iterdir():
        if args.keep_graphs and child.name == "graphs":
            continue
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    shutil.copytree(WEB / "static", DIST / "static")
    (DIST / ".nojekyll").write_text("", encoding="utf-8")  # GitHub Pages serves the files as they are, without Jekyll
    g = Graphs(args.keep_graphs)

    traces, sources, models, gpus = archive.load_inference()
    an = archive.load_analysis()
    lib = archive.load_kavier_library()
    ft = archive.load_finetuning(set(lib["llms"]), set(lib["gpus"]))
    runs = archive.load_kavier_runs([t["trace_id"] for t in traces])
    splitwise = archive.load_splitwise()
    example = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    ft_example = json.loads(FT_EXAMPLE.read_text(encoding="utf-8"))

    def download(rel_path: str, src: Path) -> str:
        if args.download_base:
            return f"{args.download_base.rstrip('/')}/{rel_path}"
        if not args.copy_data:  # the file as it is in the repository
            return f"{texts.REPO}/raw/main/{src.resolve().relative_to(archive.ROOT).as_posix()}"
        dest = DIST / "data" / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return f"data/{rel_path}"

    # inference traces: statistics and graphs from the parquet files that are in the repository
    shown = [t for t in traces if t["row_count"] > 0]
    dropped = [t for t in traces if t["row_count"] == 0]
    points, slugs = {}, {t["trace_id"]: t["slug"] for t in shown}
    for t in shown:
        t["analysis"] = archive.analysis_for(t["trace_id"], an)
        t["kavier_cols"], t["kavier_notes"] = archive.kavier_columns(t)
        t["graphs"] = []
        if t["local"]:
            df = archive.read_frame(t)
            archive.add_frame_stats(t, df)
            arrival = df["arrival_s"].dropna() if "arrival_s" in df else None
            if arrival is not None and len(arrival):
                t["duration_s"] = float(arrival.max() - arrival.min())
            t["graphs"] = inference_graphs(t, df, g)
            points[t["trace_id"]] = compare_points(df)
            t["download"] = download(t["file"], t["path"])
            del df
        else:
            t["download"] = None
            fs = t["analysis"]["fail_session"]
            if fs:
                t["sessions"] = fs["sessions"]
            unlimited = t["analysis"]["kv_unlimited"]
            if unlimited and unlimited.get("duration_s"):
                t["duration_s"] = unlimited["duration_s"]
            elif t["trace_id"] in PERIODS:
                t["duration_text"], t["duration_s"], t["duration_note"] = PERIODS[t["trace_id"]]
        t["stats"] = archive.statistics_rows(t, t["analysis"]["medians"])
        t["fill_sorted"] = [(c, t["column_fill"].get(c, 0)) for c in texts.COLUMNS]
        model = next((s for s in lib["llms"].values() if s["hf_id"] and s["hf_id"] == t.get("model_id")), None)
        t["kavier_llm"] = model["key"] if model else None
        t["kavier_runs"] = [r for r in runs if r["trace_id"] == t["trace_id"]]
        t["splitwise"] = [r for r in splitwise["phase"] if r["trace"] == t["trace_id"]]
    curves = {key: {slugs[tid]: p[key] for tid, p in points.items() if key in p} for key, *_ in COMPARE_METRICS}

    for f in ft:
        f["graphs"] = finetuning_graphs(f, g)
        f["download"] = download(f"fine-tuning/{f['source_key']}/{f['path'].name}", f["path"])
    ft_types = archive.ft_field_types(ft[0]["schema"]) if ft else {}

    # banner: input against output tokens of every hosted request
    def banner(path):
        xs, ys = [], []
        rng = np.random.default_rng(0)
        for t in shown:
            if t["local"]:
                tab = archive.pq.read_table(t["path"], columns=["num_input_tokens", "num_output_tokens"]).to_pandas()
                tab = tab.dropna()
                if len(tab) > 40000:
                    tab = tab.iloc[rng.choice(len(tab), 40000, replace=False)]
                xs.append(tab["num_input_tokens"].to_numpy())
                ys.append(tab["num_output_tokens"].to_numpy())
        plots.banner(np.concatenate(xs), np.concatenate(ys), path)
    g.make("graphs/banner.png", banner)

    # Kavier: our models, Swiss AI requests per model, power-trace runs per model
    swiss = {r["model_id"]: r["requests"] for r in an["fail_models"].get("swissai/all", [])}
    swiss_total = next((t["row_count"] for t in traces if t["trace_id"] == "swissai/all"), None)
    power = next((f for f in ft if f["source_key"] == "power_trace"), None)
    power_runs = power["frame"]["workload.model_name"].value_counts().to_dict() if power is not None else {}
    for spec in lib["llms"].values():
        hf = spec["hf_id"]
        names = {hf, hf.replace("swiss-ai/", "swissai/")} if hf else set()
        match = next((n for n in names if n in swiss), None)
        spec["swiss_model"], spec["swiss_requests"] = match, swiss.get(match)
        spec["power_runs"] = power_runs.get(spec["key"], 0)
    added = [s for s in lib["llms"].values() if s["added"]]
    covered = sum(s["swiss_requests"] or 0 for s in lib["llms"].values() if s["swiss_requests"])

    env = Environment(loader=FileSystemLoader(WEB / "templates"), autoescape=select_autoescape(["html"]),
                      trim_blocks=True, lstrip_blocks=True)
    env.filters.update(fmt=fmt, pct=pct, dur=dur, size=size, fill_style=fill_style, share_label=share_label,
                       share_pct=share_pct, blob=blob, table_view=table_view, cell=cell)
    env.tests["contains"] = lambda seq, item: item in (seq or [])
    env.tests["filled"] = filled
    by_domain = {d: [t for t in shown if t["domain"] == d] for d in texts.DOMAIN_ORDER}
    common = {
        "texts": texts,
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "year": datetime.now(timezone.utc).year,
        "n_traces": len(shown), "n_sources": len(sources), "n_requests": sum(t["row_count"] for t in shown),
        "n_ft": len(ft), "n_jobs": sum(f["jobs"] for f in ft), "n_ft_sources": len(texts.FT_SOURCES),
    }

    def render(template, out, **ctx):
        (DIST / out).write_text(env.get_template(template).render(**common, **ctx), encoding="utf-8")

    render("index.html", "index.html", page="home", sources=sources)
    render("traces.html", "traces.html", page="traces", traces=shown, dropped=dropped, sources=sources, ft=ft,
           domains=texts.DOMAIN_ORDER, columns=texts.COLUMNS)
    for t in shown:
        render("trace.html", f"{t['slug']}.html", page="traces", t=t, an=t["analysis"])
    for f in ft:
        render("ft_trace.html", f"{f['slug']}.html", page="traces", f=f, types=ft_types)

    compare_data = {
        "slots": [c for c, _ in plots.SLOTS], "dashes": [ls for _, ls in plots.SLOTS],
        "default": [slugs[t] for t in COMPARE_DEFAULT if t in slugs],
        "metrics": {k: {"x": xlabel, "y": ylabel} for k, _, xlabel, ylabel, _ in COMPARE_METRICS},
        "curves": curves,
        "traces": [{
            "id": t["trace_id"], "slug": t["slug"], "domain": t["domain"],
            "stats": {
                "Domain": t["domain"], "Requests": fmt(t["row_count"]), "Sessions": fmt(t["sessions"]),
                "Duration": t.get("duration_text") or dur(t["duration_s"]),
                "Median input tokens": fmt(t["median_input"]),
                "95th percentile input": fmt(t["percentiles"]["num_input_tokens"].get("p95")),
                "Median output tokens": fmt(t["median_output"]),
                "95th percentile output": fmt(t["percentiles"]["num_output_tokens"].get("p95")),
                "Input share of all tokens": pct((t["analysis"]["token_share"] or {}).get("input_share")),
                "Median latency (s)": fmt((t["percentiles"].get("latency_s") or {}).get("p50")),
                "Median time between arrivals (s)": fmt((t["analysis"]["medians"] or {}).get("inter_arrival_s_median")),
                "Median requests per session": fmt((t["analysis"]["medians"] or {}).get("requests_per_session_median")),
                "Error rate": pct((t["analysis"]["failures"] or {}).get("error_share")),
            },
        } for t in shown],
    }
    render("compare.html", "compare.html", page="compare", traces=shown, by_domain=by_domain, ft=ft,
           compare_slots=plots.SLOTS,
           metrics=COMPARE_METRICS, compare_json=json.dumps(compare_data, separators=(",", ":")),
           columns=texts.COLUMNS, groups=texts.COLUMN_GROUPS, ft_groups=texts.FT_GROUPS)

    types = {f.name: str(f.type).replace("list<element: int64>", "list<int64>")
             for f in archive.pq.read_schema(next(t["path"] for t in shown if t["local"]))}
    render("format.html", "format.html", page="format", groups=texts.COLUMN_GROUPS, types=types, traces=shown,
           examples=column_examples(shown, example, an), uml=uml_objects(), trace_fields=texts.TRACE_FIELDS,
           rules=texts.RULES, workflow=texts.WORKFLOW, analysis_step=texts.ANALYSIS_STEP, ex=example,
           ex_raw=json.dumps(example["raw"], indent=2), unified_rules=unified_rules(), ft=ft, ft_types=ft_types,
           ft_groups=texts.FT_GROUPS, ft_uml=ft_uml(ft_types), ft_workflow=texts.FT_WORKFLOW,
           ft_analysis_step=texts.FT_ANALYSIS_STEP, ftx=ft_example, ft_rules=texts.FT_EXAMPLE_RULES,
           ftx_parsed=json.dumps(ft_example["parsed"], indent=2, ensure_ascii=False),
           ftx_unified=json.dumps(ft_example["unified"], indent=2, ensure_ascii=False))

    for img in splitwise["images"]:
        dest = DIST / "graphs" / "splitwise" / img.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img, dest)
    render("kavier.html", "kavier.html", page="kavier", traces=shown, ft=ft, lib=lib, added=added,
           llms=sorted(lib["llms"].values(), key=lambda s: (s["added"] is None, s["key"].lower())),
           gpus=list(lib["gpus"].values()), swiss_total=swiss_total, covered=covered, runs=runs, splitwise=splitwise,
           ex=example, methods=sorted(archive.KAVIER_METHODS))
    render("publications.html", "publications.html", page="publications", years=publications(sources, traces, ft))
    render("about.html", "about.html", page="about", rejected=texts.REJECTED, removed=removed_data(traces, shown))

    print(f"Built {DIST}: {len(shown)} inference traces ({sum(t['local'] for t in shown)} with graphs), "
          f"{len(ft)} fine-tuning traces, {g.drawn} graphs drawn")


if __name__ == "__main__":
    main()
