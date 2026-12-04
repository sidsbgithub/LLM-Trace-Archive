"""Load what the site shows: inference and fine-tuning traces, analysis results, the Kavier fork and its runs.

Every number on the site comes from here, read from the files in the repository at build time.
"""
from __future__ import annotations

import ast
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import texts

ROOT = Path(__file__).resolve().parent.parent
INF = ROOT / "traces" / "inference"
PARSED = INF / "parsed_data"
META = PARSED / "metadata"
ANALYSIS = INF / "analysis_results"
SPLITWISE = INF / "kavier_results" / "splitwise"
KAVIER_OUTPUT = ROOT / "kavier_output"
FT = ROOT / "traces" / "fine-tuning"
FT_UNIFIED = FT / "data" / "unified"
KAVIER = ROOT / "external" / "kavier"
KAVIER_LIB = KAVIER / "src" / "kavier" / "sdk" / "library"
LLM_FILE = "src/kavier/sdk/library/llm.py"

sys.path.insert(0, str(INF / "kavier_scripts"))
import to_kavier  # noqa: E402  (the converter itself: the site applies its rules, not a copy of them)

NOT_HOSTED = {
    "ghcp-2026": ("build", "Not hosted here: the file is 208 MB, over GitHub's limit of 100 MB. Build it with the "
                           "download and parser scripts."),
    "swissai": ("restricted", "Not hosted here: the licence is unclear, so we do not redistribute the raw or the parsed "
                              "files. Build it with the download and parser scripts."),
}
# kavier_data columns that README.md documents for traces whose parquet file is not in the repository.
README_KAVIER_TOKENS = {"swissai/qwen3-32b-buckets-sample": ["input_tokens"]}
NUMERIC = [  # (column, label, unit) of the statistics tables
    ("num_input_tokens", "Input tokens", "tokens"),
    ("num_output_tokens", "Output tokens", "tokens"),
    ("num_cached_tokens", "Cached input tokens", "tokens"),
    ("latency_s", "Latency", "s"),
    ("image_count", "Images per request", "images"),
    ("max_tokens", "Max tokens", "tokens"),
]
FRAME_COLUMNS = ["arrival_s", "num_input_tokens", "num_output_tokens", "latency_s", "session_id", "num_cached_tokens",
                 "image_count", "input_type", "status", "max_tokens"]


# ---------------------------------------------------------------- helpers

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def number(value: str):
    """CSV text -> int, float, None or the text itself."""
    if value is None or value == "":
        return None
    try:
        f = float(value)
    except ValueError:
        return value
    if f != f:
        return None
    return int(f) if re.fullmatch(r"-?\d+", value.strip()) else f


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return [{k: number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def group_by(rows: list[dict], key="trace") -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(str(r[key]), []).append(r)
    return out


def slug(trace_id: str) -> str:
    return trace_id.replace("/", "_")


def git(*args, cwd=ROOT) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True,
                              encoding="utf-8").stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def stats_of(values) -> dict | None:
    """min, p25, mean, p50, p75, p95, p99, max, std, cov of the finite values."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    p = np.percentile(v, [0, 25, 50, 75, 95, 99, 100])
    mean, std = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return {"min": p[0], "p25": p[1], "mean": mean, "p50": p[2], "p75": p[3], "p95": p[4], "p99": p[5], "max": p[6],
            "std": std, "cov": std / mean if mean else None, "n": len(v)}


# ---------------------------------------------------------------- inference

def year_of(trace: dict, source: dict) -> tuple[int | None, bool]:
    """Year of the start time, or of the publication (second value True) if the trace has no start time."""
    if trace.get("start_time_utc"):
        return int(trace["start_time_utc"][:4]), False
    years = re.findall(r"(?:19|20)\d\d", source.get("venue") or "")
    return (int(years[-1]) if years else None), True


def load_inference() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    sources = read_json(META / "sources.json")
    by_source = {s["source_id"]: s for s in sources}
    traces = []
    for t in read_json(META / "traces.json"):
        s = by_source[t["source_id"]]
        path = PARSED / t["file"] if t.get("file") else None
        local = bool(path and path.exists())
        year, published = year_of(t, s)
        pct = t.get("percentiles") or {}
        arrival = pct.get("arrival_s")
        if local:
            hosted, note = "download", ""
        elif t["row_count"] == 0:
            hosted, note = "empty", "; ".join(t["rows_dropped"])
        else:
            hosted, note = NOT_HOSTED.get(t["source_id"], ("build", "Not in the repository."))
        traces.append({
            **t,
            "source": s,
            "license_short": "unclear" if s["license"].startswith("unclear") else s["license"],
            "domain": texts.DOMAINS.get(t["trace_id"]),
            "slug": slug(t["trace_id"]),
            "path": path if local else None,
            "local": local,
            "size_bytes": path.stat().st_size if local else None,
            "hosted": hosted,
            "hosted_note": note,
            "year": year,
            "year_published": published,
            "duration_s": arrival["max"] - arrival["min"] if arrival else None,
            "median_input": (pct.get("num_input_tokens") or {}).get("p50"),
            "median_output": (pct.get("num_output_tokens") or {}).get("p50"),
            "with_data": [c for c in texts.COLUMNS if (t.get("column_fill") or {}).get(c, 0) > 0],
            "sessions": None,
            "frame_stats": {},
        })
    models = read_json(META / "models.json")
    gpus = read_json(META / "gpus.json")
    return traces, sources, models, gpus


def read_frame(trace: dict):
    """The columns of a local trace that the statistics and graphs need, as a pandas DataFrame."""
    cols = [c for c in FRAME_COLUMNS if trace["column_fill"].get(c, 0) > 0]
    return pq.read_table(trace["path"], columns=cols).to_pandas()


def add_frame_stats(trace: dict, df) -> None:
    """Statistics that need the rows: standard deviations, sessions, inter-arrival times, Kavier rows."""
    fs = trace["frame_stats"]
    for col, _, _ in NUMERIC:
        if col in df:
            fs[col] = stats_of(df[col])
    if "arrival_s" in df:
        arrival = np.sort(df["arrival_s"].dropna().to_numpy())
        fs["inter_arrival_s"] = stats_of(np.diff(arrival))
    if "session_id" in df:
        per_session = df["session_id"].dropna().value_counts().to_numpy()
        trace["sessions"] = int(len(per_session))
        fs["requests_per_session"] = stats_of(per_session)
    both = df["num_input_tokens"].notna() & df["num_output_tokens"].notna()
    trace["kavier_rows"] = int(both.sum())


def statistics_rows(trace: dict, medians: dict | None) -> list[dict]:
    """Rows of the request statistics table: percentiles from traces.json, std and derived rows from the parquet file."""
    rows = []
    pct, fs = trace.get("percentiles") or {}, trace["frame_stats"]
    for col, label, unit in NUMERIC:
        p = pct.get(col)
        if not p:
            continue
        f = fs.get(col) or {}
        rows.append({"label": label, "unit": unit, "column": col, **{k: p.get(k) for k in
                     ("min", "p25", "mean", "p50", "p75", "p95", "p99", "max")},
                     "std": f.get("std"), "cov": f.get("cov")})
    for key, label, unit in (("inter_arrival_s", "Time between arrivals", "s"),
                             ("requests_per_session", "Requests per session", "requests")):
        f = fs.get(key)
        if f:
            rows.append({"label": label, "unit": unit, "column": None, **f})
        elif medians and key == "inter_arrival_s" and medians.get("inter_arrival_s_median") is not None:
            rows.append({"label": label, "unit": unit, "column": None, "p50": medians["inter_arrival_s_median"]})
        elif medians and key == "requests_per_session" and medians.get("requests_per_session_median") is not None:
            rows.append({"label": label, "unit": unit, "column": None, "p50": medians["requests_per_session_median"]})
    return rows


def kavier_columns(trace: dict) -> tuple[list[str], list[str]]:
    """Columns that to_kavier.py writes for this trace, and notes on what it leaves out."""
    fill, notes = trace.get("column_fill") or {}, []
    cols = ["num_input_tokens", "num_output_tokens"]
    if fill.get("session_id", 0) > 0:
        cols.append("session_id")
    for name, (hashes, count) in to_kavier.TOKENS.items():
        if fill.get(hashes, 0) <= 0:
            continue
        if trace["local"]:
            share = to_kavier.coverage(pq.ParquetFile(trace["path"]), hashes, count, trace["tokens_per_hash_block"])
            if share >= to_kavier.MIN_COVERAGE:
                cols.append(name)
            else:
                notes.append(f"No {name}: the hashes cover only {share:.1%} of the tokens, below the "
                             f"{to_kavier.MIN_COVERAGE:.0%} that to_kavier.py requires.")
        elif name in README_KAVIER_TOKENS.get(trace["trace_id"], []):
            cols.append(name)
    return cols, notes


# ---------------------------------------------------------------- analysis results

def load_analysis() -> dict:
    a = ANALYSIS
    latency = read_csv(a / "latency" / "latency_causes.csv")
    for r in latency:
        r["base"], _, variant = r["trace"].partition(" (")
        r["variant"] = variant.rstrip(")") or None
    return {
        "medians": {r["trace"]: r for r in read_csv(a / "medians" / "medians.csv")},
        "token_share": {r["trace"]: r for r in read_csv(a / "token_share" / "token_share.csv")},
        "latency": group_by(latency, "base"),
        "kv_size": group_by(read_csv(a / "kv_cache" / "hits_by_cache_size.csv")),
        "kv_ttl": {r["trace"]: r for r in read_csv(a / "kv_cache" / "hits_by_ttl.csv")},
        "kv_unlimited": {r["trace"]: r for r in read_csv(a / "kv_cache" / "hits_unlimited.csv")},
        "kv_observed": group_by(read_csv(a / "kv_cache" / "hits_observed.csv")),
        "failures": {r["trace"]: r for r in read_csv(a / "failures" / "failures.csv")},
        "fail_initiator": group_by(read_csv(a / "failures" / "failures_by_initiator.csv")),
        "fail_session": {r["trace"]: r for r in read_csv(a / "failures" / "failures_by_session.csv")},
        "fail_models": group_by(read_csv(a / "failures" / "failures_by_model_ghcp-2026.csv")
                                + read_csv(a / "failures" / "failures_by_model_swissai.csv")),
    }


def analysis_for(trace_id: str, an: dict) -> dict:
    models = sorted(an["fail_models"].get(trace_id, []), key=lambda r: -(r["requests"] or 0))
    return {
        "medians": an["medians"].get(trace_id),
        "token_share": an["token_share"].get(trace_id),
        "latency": an["latency"].get(trace_id, []),
        "kv_size": an["kv_size"].get(trace_id, []),
        "kv_ttl": an["kv_ttl"].get(trace_id),
        "kv_unlimited": an["kv_unlimited"].get(trace_id),
        "kv_observed": an["kv_observed"].get(trace_id, []),
        "failures": an["failures"].get(trace_id),
        "fail_initiator": an["fail_initiator"].get(trace_id, []),
        "fail_session": an["fail_session"].get(trace_id),
        "fail_models": models[:10],
        "fail_models_total": len(models),
    }


# ---------------------------------------------------------------- Kavier

OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
       ast.Div: lambda a, b: a / b}


def constant(node):
    """Value of a spec field: a literal, or arithmetic on numbers (mfu_factor=0.1554 * 1513 / 756)."""
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](constant(node.left), constant(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -constant(node.operand)
    return ast.literal_eval(node)


def parse_specs(path: Path, cls: str) -> dict[str, dict]:
    """Entries of a Kavier spec library (a dict of Spec(...) calls), with the comment on the key's line."""
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    out = {}
    for node in ast.walk(ast.parse(src)):
        if not isinstance(node, ast.Dict):
            continue
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant) and isinstance(value, ast.Call) and getattr(value.func, "id", "") == cls:
                fields = {}
                for kw in value.keywords:
                    try:
                        fields[kw.arg] = constant(kw.value)
                    except (ValueError, TypeError):
                        fields[kw.arg] = None
                line = lines[key.lineno - 1]
                fields["comment"] = line.split("#", 1)[1].strip() if "#" in line else ""
                out[key.value] = fields
    return out


def spec_keys(text: str) -> set[str]:
    return set(re.findall(r'^\s+"([^"]+)": LLMSpec\(', text, flags=re.M))


def fork_additions() -> tuple[dict[str, dict], str | None]:
    """Models that our fork adds to the upstream library: key -> commit; and the fork's branch."""
    base = git("merge-base", "HEAD", "origin/master", cwd=KAVIER)
    log = git("log", "--reverse", "--format=%H|%h|%ad|%s", "--date=short", f"{base.strip()}..HEAD", "--", LLM_FILE,
              cwd=KAVIER) if base else None
    added = {}
    for line in (log or "").splitlines():
        full, short, date, subject = line.split("|", 3)
        before = git("show", f"{full}^:{LLM_FILE}", cwd=KAVIER) or ""
        after = git("show", f"{full}:{LLM_FILE}", cwd=KAVIER) or ""
        for key in sorted(spec_keys(after) - spec_keys(before)):
            added[key] = {"hash": full, "short": short, "date": date, "subject": subject}
    branch = git("rev-parse", "--abbrev-ref", "HEAD", cwd=KAVIER)
    return added, branch.strip() if branch else None


def load_kavier_library() -> dict:
    llms = parse_specs(KAVIER_LIB / "llm.py", "LLMSpec")
    gpus = parse_specs(KAVIER_LIB / "gpu.py", "GPUSpec")
    added, branch = fork_additions()
    for key, spec in llms.items():
        spec["key"] = key
        spec["added"] = added.get(key)
        # the Hugging Face model a spec was taken from, where the comment names one ("org/name (notes)")
        m = re.match(r"([\w.-]+/[\w.-]+)", spec["comment"])
        spec["hf_id"] = m.group(1) if m else None
    for key, spec in gpus.items():
        spec["key"] = key
    return {"llms": llms, "gpus": gpus, "branch": branch}


def parse_summary(text: str) -> dict:
    """The SIMULATION SUMMARY block of a kavier inference run -> {field: text}."""
    out = {}
    for line in text.splitlines():
        if "|" in line:
            key, value = line.split("|", 1)
            out[key.strip()] = value.strip()
    return out


def first_number(text: str | None) -> float | None:
    m = re.search(r"-?[\d,]+(?:\.\d+)?", text or "")
    return float(m.group(0).replace(",", "")) if m else None


def load_kavier_runs(trace_ids: list[str]) -> list[dict]:
    """The latest run per <trace>_<llm>_<gpu> folder in kavier_output/ (runs outside such folders are skipped)."""
    by_dash = {t.replace("/", "-"): t for t in trace_ids}
    runs = []
    for folder in sorted(p for p in KAVIER_OUTPUT.glob("*") if p.is_dir()):
        trace = next((tid for dash, tid in by_dash.items() if folder.name.startswith(dash + "_")), None)
        stamps = sorted(p for p in folder.iterdir() if (p / "_sim_results.txt").exists()) if trace else []
        if not stamps:
            continue
        s = parse_summary((stamps[-1] / "_sim_results.txt").read_text(encoding="utf-8"))
        runs.append({
            "trace_id": trace, "llm": s.get("Model"), "gpu": s.get("GPU"), "runs": len(stamps),
            "date": stamps[-1].name[:10], "kv_cache": s.get("KV cache enabled"), "prefix_cache": s.get("Prefix cache"),
            "prefill_s": first_number(s.get("Prefill time")), "decode_s": first_number(s.get("Decode time")),
            "total_s": first_number(s.get("Total time")), "p95_ms": first_number(s.get("p95 latency")),
            "hit_ratio": s.get("Cache hit ratio"),
        })
    return runs


def load_splitwise() -> dict:
    return {
        "phase": read_csv(SPLITWISE / "gpu_per_phase.csv"),
        "measured": read_csv(SPLITWISE / "gpu_per_phase_measured.csv"),
        "configs": read_csv(SPLITWISE / "configurations.csv"),
        "images": [p for p in (SPLITWISE / "gpu_per_phase.png", SPLITWISE / "configurations.png") if p.exists()],
    }


# ---------------------------------------------------------------- fine-tuning

FT_NUMERIC = [  # (flattened field, label, unit)
    ("execution.train_runtime", "Run time", "s"),
    ("scheduling.queue_time", "Queue time", "s"),
    ("execution.gpu_time", "GPU time", "GPU-s"),
    ("execution.init_time_s", "Initialization time", "s"),
    ("workload.total_gpus", "GPUs per job", "GPUs"),
    ("workload.number_gpus", "GPUs per node", "GPUs"),
    ("workload.number_nodes", "Nodes per job", "nodes"),
    ("workload.tokens_per_sample", "Tokens per sample", "tokens"),
    ("workload.batch_size", "Batch size per GPU", "samples"),
    ("training.global_batch_size", "Global batch size", "samples"),
    ("power_per_gpu", "Power per GPU (mean)", "W"),
    ("energy.energy_wh", "Energy", "Wh"),
    ("energy.p99_total_power_w", "Total power, p99", "W"),
    ("benchmark.final_eval_accuracy", "Final evaluation accuracy", ""),
    ("scheduling.cpu_num", "CPUs per job", "CPUs"),
]
KAVIER_METHODS = {"alora", "full", "gptq-lora", "lora", "qlora"}  # choices of `kavier training --method`


def load_finetuning(llm_keys: set[str], gpu_keys: set[str]) -> list[dict]:
    traces = []
    for path in sorted(FT_UNIFIED.glob("*/*.parquet")):
        source, name = path.parent.name, path.stem
        info = texts.FT_SOURCES[source]
        table = pq.read_table(path)
        df = table.flatten().to_pandas()
        n = len(df)
        fill = {c: float(df[c].notna().mean()) for c in df.columns}
        # README: power per GPU = the run's mean total power / its GPU count
        df["power_per_gpu"] = df["energy.mean_total_power_w"] / (df["workload.number_gpus"] * df["workload.number_nodes"])

        version = re.search(r"v(\d+\.\d+)", name)
        cluster = name.rsplit("_", 1)[-1].capitalize() if source == "acme_trace" else None
        fmt = {"version": "v" + version.group(1) if version else "", "cluster": cluster}
        times = None
        for col in ("scheduling.submit_time", "execution.start_time"):
            if col in df and df[col].notna().any():
                times = df[col].dropna()
                break
        year, published = (int(times.min().year), False) if times is not None else (info["year"], True)

        work = df[[f"workload.{f}" for f in texts.KAVIER_TRAINING_FIELDS]]
        complete = work.notna().all(axis=1)
        known = (df["workload.model_name"].isin(llm_keys) & df["workload.gpu_model"].isin(gpu_keys)
                 & df["workload.method"].isin(KAVIER_METHODS))
        stats = []
        for col, label, unit in FT_NUMERIC:
            if col in df and df[col].notna().any():
                stats.append({"label": label, "unit": unit, "column": col, **stats_of(df[col])})
        states = df["execution.state"].value_counts().to_dict() if "execution.state" in df else {}
        traces.append({
            "trace_id": f"{source}/{name}", "source_key": source, "name": name, "slug": name, "info": info,
            "title": info["name"] + (f" {cluster}" if cluster else "") + (f" {fmt['version']}" if version else ""),
            "description": info["description"].format(**fmt),
            "repository": info["repository"].format(version=version.group(1)) if version else info["repository"],
            "license": texts.FT_LICENSE_EXCEPTIONS.get(name, info["license"]),
            "path": path, "size_bytes": path.stat().st_size, "jobs": n, "valid": int(df["is_valid"].sum()),
            "year": year, "year_published": published,
            "first": times.min() if times is not None else None, "last": times.max() if times is not None else None,
            "users": int(df["scheduling.user"].nunique()) if "scheduling.user" in df and df["scheduling.user"].notna().any() else None,
            "gpu_models": df["workload.gpu_model"].value_counts().to_dict(),
            "models": df["workload.model_name"].value_counts().to_dict(),
            "methods": df["workload.method"].value_counts().to_dict(),
            "companies": df["benchmark.company"].value_counts().to_dict() if "benchmark.company" in df else {},
            "states": states, "stats": stats, "fill": fill,
            "kavier": {
                "present": [f for f in texts.KAVIER_TRAINING_FIELDS if fill.get(f"workload.{f}", 0) > 0],
                "missing": [f for f in texts.KAVIER_TRAINING_FIELDS if fill.get(f"workload.{f}", 0) == 0],
                "complete": int(complete.sum()), "known": int((complete & known).sum()),
                "known_models": sorted(df.loc[complete & known, "workload.model_name"].unique()),
                "example": next(({"job_id": r["job_id"], **{f: r[f"workload.{f}"] for f in texts.KAVIER_TRAINING_FIELDS}}
                                 for _, r in df[complete & known].head(1).iterrows()), None),
            },
            "frame": df,
            "schema": table.schema,
        })
    return traces


def ft_field_types(schema) -> dict[str, str]:
    """Flattened field -> Arrow type, from the parquet schema."""
    out = {}
    for field in schema:
        if str(field.type).startswith("struct"):
            for child in field.type:
                out[f"{field.name}.{child.name}"] = str(child.type)
        else:
            out[field.name] = str(field.type)
    return out
