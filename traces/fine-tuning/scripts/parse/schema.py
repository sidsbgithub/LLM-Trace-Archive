"""Unified fine-tuning format (see README): one row per job, one struct per class, and the writer the parse scripts share."""

import functools
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

FT_DIR = Path(__file__).resolve().parents[2]
CONVERTED = FT_DIR / "data/converted"
PARQUET = FT_DIR / "data/parquet"

TS = pa.timestamp("ms", tz="UTC")
SCHEMA = pa.schema([
    ("source", pa.string()),
    ("trace", pa.string()),
    ("job_id", pa.string()),
    ("workload", pa.struct([  # Kavier training input, same names as the converted CSVs
        ("model_name", pa.string()),
        ("method", pa.string()),
        ("gpu_model", pa.string()),
        ("tokens_per_sample", pa.int64()),
        ("batch_size", pa.int64()),
        ("number_gpus", pa.int64()),
        ("number_nodes", pa.int64()),
    ])),
    ("training", pa.struct([
        ("total_tokens", pa.int64()),
        ("grad_accum_steps", pa.int64()),
        ("global_batch_size", pa.int64()),
        ("precision", pa.string()),
    ])),
    ("execution", pa.struct([
        ("state", pa.string()),
        ("submit_time", TS),
        ("start_time", TS),
        ("end_time", TS),
        ("queue_time_s", pa.float64()),
        ("runtime_s", pa.float64()),
    ])),
    ("energy", pa.struct([
        ("energy_wh", pa.float64()),
        ("mean_power_w", pa.float64()),
        ("max_power_w", pa.float64()),
    ])),
])


def _array(values, type, n):
    """Column values (Series, list or None) -> Arrow array of `type`; NaN becomes null."""
    if values is None:
        return pa.nulls(n, type)
    values = pd.Series(values).reset_index(drop=True)
    if pa.types.is_integer(type):
        values = values.astype("Int64")
    elif pa.types.is_timestamp(type):
        values = pd.to_datetime(values, utc=True)
    array = pa.Array.from_pandas(values, type=type)
    # pandas keeps strings in Arrow, and from_pandas returns those as a ChunkedArray.
    return array.combine_chunks() if isinstance(array, pa.ChunkedArray) else array


def _struct(type, columns, n):
    """One class: its fields from `columns`, missing fields null; the class is null on rows where every field is."""
    children = [_array(columns.get(f.name), f.type, n) for f in type]
    unknown = set(columns) - {f.name for f in type}
    if unknown:
        raise KeyError(f"not in the schema: {', '.join(sorted(unknown))}")
    all_null = functools.reduce(pc.and_, [pc.is_null(c) for c in children])
    return pa.StructArray.from_arrays(children, fields=list(type), mask=all_null)


def write(df, source, trace, job_id, training=None, execution=None, energy=None):
    """Write `df` (a converted CSV) as data/parquet/<source>/<trace>.parquet.

    workload is copied from the CSV's Kavier columns; training, execution and energy map field -> column values.
    """
    n = len(df)
    columns = {
        "source": [source] * n,
        "trace": [trace] * n,
        "job_id": pd.Series(job_id).astype(str),
        "workload": {f.name: df[f.name] for f in SCHEMA.field("workload").type},
        "training": training or {},
        "execution": execution or {},
        "energy": energy or {},
    }
    arrays = [
        _struct(f.type, columns[f.name], n) if pa.types.is_struct(f.type) else _array(columns[f.name], f.type, n)
        for f in SCHEMA
    ]
    table = pa.Table.from_arrays(arrays, schema=SCHEMA)
    output = PARQUET / source / f"{trace}.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output)
    print(f"Wrote {n} rows to {output}")
