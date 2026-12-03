"""The unified format: schema, row rule, parquet writer, trace statistics and the metadata files.

Output (parsed_data/):
  <source>/<trace>.parquet   one row per LLM request, the columns of SCHEMA for every trace; unknown values are null
  metadata/sources.json      one entry per source (paper, venue, link, repository, licence)
  metadata/traces.json       one entry per trace (start time, known issues, row counts, percentiles, ...)
  metadata/models.json       one entry per model_id, with the fields Kavier's LLMSpec needs
  metadata/gpus.json         one entry per GPU, with the fields Kavier's GPUSpec needs

Nothing is made up: a field that the source does not have stays null.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw_data"
OUT_DIR = ROOT / "parsed_data"
META_DIR = OUT_DIR / "metadata"

SCHEMA = pa.schema([
    # core
    pa.field("trace_id", pa.string(), nullable=False),        # "<source>/<trace>", as in traces.json
    pa.field("request_index", pa.int64(), nullable=False),    # 0..n-1 in arrival order (submission order if no arrivals)
    pa.field("num_input_tokens", pa.int64()),                 # whole prompt; null only in rows kept for their status
    pa.field("num_output_tokens", pa.int64()),
    # arrival, hardware, model
    pa.field("arrival_s", pa.float64()),                      # seconds since start_time_utc / the start of the trace
    pa.field("gpu_id", pa.string()),                          # null if the whole trace has one GPU (see traces.json)
    pa.field("model_id", pa.string()),                        # null if the whole trace has one model (see traces.json)
    # conversations and sessions
    pa.field("session_id", pa.int64()),
    pa.field("turn_id", pa.int64()),                          # from 0 within the session
    pa.field("parent_request_index", pa.int64()),             # request_index of the previous turn, if the source links them
    # agentic requests
    pa.field("call_id", pa.int64()),                          # LLM call within the turn, from 0
    pa.field("initiator", pa.string()),                       # user / agent
    # further attributes
    pa.field("num_cached_tokens", pa.int64()),                # part of num_input_tokens served from the prefix cache
    pa.field("status", pa.string()),                          # ok / error / cancelled / unknown
    pa.field("image_count", pa.int64()),
    pa.field("hashed_input", pa.list_(pa.int64())),           # block hashes; block size: tokens_per_hash_block in traces.json
    pa.field("hashed_output", pa.list_(pa.int64())),
    pa.field("input_text", pa.string()),
    pa.field("latency_s", pa.float64()),                      # end to end; completion = arrival_s + latency_s
    pa.field("max_tokens", pa.int64()),                       # output limit set by the client
    pa.field("input_type", pa.string()),                      # as logged: text, image, api, ...
])
STATUSES = ["ok", "error", "cancelled", "unknown"]
STAT_COLUMNS = ["num_input_tokens", "num_output_tokens", "num_cached_tokens", "image_count", "latency_s", "max_tokens"]
PERCENTILES = [1, 5, 25, 50, 75, 90, 95, 99]
ROWS_PER_GROUP = 500_000

# Delta encoding suits sorted and consecutive integers (indices, block hashes); text is dictionary encoded.
DICTIONARY = ["trace_id", "gpu_id", "model_id", "initiator", "status", "input_type", "num_input_tokens",
              "num_output_tokens", "num_cached_tokens", "image_count", "max_tokens", "turn_id", "call_id", "latency_s"]
DELTA = ["request_index", "session_id", "parent_request_index", "hashed_input.list.element", "hashed_output.list.element"]


# ---------------------------------------------------------------- reading

def raw_file(source, name):
    path = RAW_DIR / source / name
    if not path.exists():
        raise FileNotFoundError(f"raw_data/{source}/{name} not found; run download_scripts/download_{source.replace('-', '_')}.py")
    return path


def read_jsonl(path, required):
    """All records of a JSONL file that have the `required` fields -> (records, rows read, {reason: rows dropped})."""
    records, read, dropped = [], 0, {}
    with open(path, "rb") as f:
        for line in f:
            if not line.strip():
                continue
            read += 1
            try:
                rec = orjson.loads(line)
                reason = None if all(k in rec for k in required) else f"record without one of: {', '.join(required)}"
            except orjson.JSONDecodeError:
                reason = "line is not valid JSON"
            if reason:
                dropped[reason] = dropped.get(reason, 0) + 1
            else:
                records.append(rec)
    return records, read, dropped


def utc(timestamp):
    """Timestamp without or with a UTC zone -> ISO 8601 text ending in Z, with only the digits it needs."""
    return pd.Timestamp(timestamp).tz_localize(None).isoformat() + "Z"


# ---------------------------------------------------------------- metadata files

def upsert(filename, key, entries):
    """Insert entries in a metadata file (a JSON list), replacing the ones with the same key."""
    META_DIR.mkdir(parents=True, exist_ok=True)
    path = META_DIR / filename
    rows = {r[key]: r for r in json.loads(path.read_text())} if path.exists() else {}
    rows.update({e[key]: e for e in entries})
    text = json.dumps([rows[k] for k in sorted(rows)], indent=2, ensure_ascii=False, allow_nan=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text + "\n")
    tmp.replace(path)


def add_models(names):
    """Add model IDs to models.json; specs that are already there stay. names: model_id -> name.

    The architecture fields are the arguments of Kavier's LLMSpec. fetch_model_specs.py fills them where the model is public.
    """
    path = META_DIR / "models.json"
    known = {m["model_id"] for m in json.loads(path.read_text())} if path.exists() else set()
    upsert("models.json", "model_id", [
        {"model_id": i, "name": n, "n_layers": None, "d_model": None, "n_heads": None, "d_head": None, "p_bytes": None,
         "m_params": None, "active_params": None, "spec_source": None} for i, n in names.items() if i not in known])


# ---------------------------------------------------------------- writing a trace

def _column(values, field):
    """Any array-like -> arrow array or chunked array; NaN becomes null. Text may stay dictionary encoded until it is written."""
    if not isinstance(values, (pa.Array, pa.ChunkedArray)):
        values = pa.array(values, from_pandas=True)
    if pa.types.is_dictionary(values.type) and pa.types.is_string(field.type):
        return values
    return values.cast(field.type)


def _stats(table):
    out = {}
    for name in STAT_COLUMNS:
        v = table[name].drop_null().to_numpy()
        if len(v):
            p = np.percentile(v, PERCENTILES)
            out[name] = {"mean": float(v.mean()), "min": v.min().item(),
                         **{f"p{q}": round(float(x), 6) for q, x in zip(PERCENTILES, p)}, "max": v.max().item()}
    return out


def _check(table, trace_id):
    n = len(table)
    for name in ("num_input_tokens", "num_output_tokens", "num_cached_tokens", "image_count", "latency_s", "arrival_s",
                 "session_id", "turn_id", "call_id"):
        low = pc.min(table[name]).as_py()
        if low is not None and low < 0:
            raise ValueError(f"{trace_id}: negative {name} ({low})")
    for name, allowed in (("status", STATUSES), ("initiator", ["user", "agent"])):
        extra = set(pc.unique(table[name]).to_pylist()) - {None, *allowed}
        if extra:
            raise ValueError(f"{trace_id}: unexpected {name} {sorted(extra)}")
    parent = table["parent_request_index"].to_numpy()
    if (parent[~np.isnan(parent)] >= np.arange(n)[~np.isnan(parent)]).any():
        raise ValueError(f"{trace_id}: a parent request comes after its child")


def write_trace(source, trace, columns, *, rows_read, description, known_issues=(), dropped=None, start_time_utc=None,
                model_id=None, gpu_id=None, status_mapping=None, tokens_per_hash_block=None):
    """Apply the row rule, order the rows, write the parquet file and the entry in traces.json.

    columns: name -> values, only the ones the source has, all in the order of the raw file. `parent_request_index`
    holds row positions in that order; they are translated to request_index here.
    rows_read and dropped (reason -> rows) include what the parser already left out.
    """
    trace_id = f"{source}/{trace}"
    data = {f.name: _column(columns[f.name], f) for f in SCHEMA if f.name in columns}
    if set(columns) != set(data):
        raise ValueError(f"{trace_id}: unknown columns {sorted(set(columns) - set(data))}")
    n = len(data["num_input_tokens"])
    dropped = dict(dropped or {})

    # Row rule: a request without token counts is only kept if it has a status.
    valid = {c: data[c].is_valid().to_numpy(zero_copy_only=False) if c in data else np.zeros(n, bool)
             for c in ("num_input_tokens", "num_output_tokens", "status")}
    keep = (valid["num_input_tokens"] & valid["num_output_tokens"]) | valid["status"]
    for has_in, has_out, what in ((False, True, "input"), (True, False, "output"), (False, False, "input and output")):
        count = int((~keep & (valid["num_input_tokens"] == has_in) & (valid["num_output_tokens"] == has_out)).sum())
        if count:
            dropped[f"no {what} token count and no status"] = count

    # request_index: arrival order, ties in the order of the raw file
    order = np.flatnonzero(keep)
    if "arrival_s" in data:
        arrival = data["arrival_s"].to_numpy(zero_copy_only=False)[order]
        order = order[np.argsort(arrival, kind="stable")]
    if "parent_request_index" in data:
        new_index = np.full(n + 1, -1)  # last entry: no parent
        new_index[order] = np.arange(len(order))
        parent = new_index[data["parent_request_index"].fill_null(n).to_numpy(zero_copy_only=False)]
        data["parent_request_index"] = pa.array(parent, mask=parent < 0)
    if len(order) < n or (np.diff(order) != 1).any():
        data = {c: v.take(pa.array(order)) for c, v in data.items()}
    rows = len(order)
    if rows + sum(dropped.values()) != rows_read:
        raise ValueError(f"{trace_id}: {rows} rows kept + {sum(dropped.values())} dropped != {rows_read} read")

    data["trace_id"] = pa.DictionaryArray.from_arrays(np.zeros(rows, "int8"), [trace_id])
    data["request_index"] = pa.array(np.arange(rows))
    table = pa.table({f.name: data[f.name] if f.name in data else pa.nulls(rows, f.type) for f in SCHEMA})
    _check(table, trace_id)

    path = OUT_DIR / f"{trace_id}.parquet"
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with pq.ParquetWriter(tmp, SCHEMA, compression="zstd", compression_level=9, use_dictionary=DICTIONARY,
                              column_encoding={c: "DELTA_BINARY_PACKED" for c in DELTA}) as writer:
            for start in range(0, rows, ROWS_PER_GROUP):
                writer.write_table(table.slice(start, ROWS_PER_GROUP).cast(SCHEMA))
        tmp.replace(path)
    else:
        path.unlink(missing_ok=True)

    status = None
    if status_mapping:
        counts = {r["values"]: r["counts"] for r in pc.value_counts(table["status"]).to_pylist()}
        status = {s: counts.get(s, 0) / rows for s in STATUSES if s != "ok"}
    upsert("traces.json", "trace_id", [{
        "trace_id": trace_id, "source_id": source, "name": trace,
        "file": str(path.relative_to(OUT_DIR)) if rows else None,
        "gpu_id": gpu_id, "model_id": model_id, "start_time_utc": start_time_utc,
        "description": description, "known_issues": list(known_issues),
        "rows_read": rows_read, "row_count": rows, "rows_dropped": dropped,
        "status_mapping": status_mapping, "error_rates": status, "tokens_per_hash_block": tokens_per_hash_block,
        "percentiles": _stats(table),
        "column_fill": {f.name: 1 - table[f.name].null_count / rows if rows else 0.0 for f in SCHEMA},
    }])
    size = f"{path.stat().st_size / 1e6:,.1f} MB" if rows else "no file written"
    print(f"  {trace_id}: {rows_read:,} rows read, {rows:,} kept, {size}")
    for reason, count in dropped.items():
        print(f"    dropped {count:,}: {reason}")


def main(source_entry, traces, doc):
    """Command line of every parser. traces: trace name -> function that parses and writes it."""
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="*", metavar="trace", help=f"traces to parse (default: all): {', '.join(traces)}")
    args = parser.parse_args()
    unknown = set(args.traces) - set(traces)
    if unknown:
        parser.error(f"unknown trace(s): {', '.join(sorted(unknown))}; choose from {', '.join(traces)}")
    print(f"{source_entry['source_id']}:")
    upsert("sources.json", "source_id", [source_entry])
    missing = []
    for name in args.traces or traces:
        try:
            traces[name](name)
        except FileNotFoundError as e:
            missing.append(name)
            print(f"  ERROR {name}: {e}", file=sys.stderr)
    if missing:
        sys.exit(f"{source_entry['source_id']}: {len(missing)} trace(s) not parsed: {', '.join(missing)}")
