"""Convert data/normalized/<source>/*.csv to data/unified/<source>/*.parquet (schema.py).

Run (from traces/fine-tuning): .venv/bin/python parquet/parquet.py
"""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from schema import SCHEMA

DATA = Path(__file__).resolve().parents[1] / "data"
LEAVES = {f.name: f.type for top in SCHEMA for f in (top.type if pa.types.is_struct(top.type) else [top])}


def column(df, f):
    if pa.types.is_struct(f.type):  # a group: null on rows where none of its fields are set
        names = [c.name for c in f.type if c.name in df]
        mask = None if not f.nullable else pa.array(df[names].isna().all(axis=1).to_numpy())
        return pa.StructArray.from_arrays([column(df, c) for c in f.type], fields=list(f.type), mask=mask)
    if f.name not in df:
        return pa.nulls(len(df), f.type)
    a = pa.array(df[f.name], type=f.type, from_pandas=True)
    return a.combine_chunks() if isinstance(a, pa.ChunkedArray) else a


for csv in sorted((DATA / "normalized").glob("*/*.csv")):
    df = pd.read_csv(csv, dtype={n: str for n, t in LEAVES.items() if t == pa.string()})
    unknown = set(df.columns) - set(LEAVES)
    assert not unknown, f"{csv.name}: columns not in schema.py: {unknown}"
    for c in df.columns:
        if pa.types.is_timestamp(LEAVES[c]):
            df[c] = pd.to_datetime(df[c], utc=True)
    # GPUs spread unevenly over nodes (11 ACME jobs) have no integer GPUs per node
    df["number_gpus"] = df["number_gpus"].where(df["number_gpus"] % 1 == 0)

    table = pa.Table.from_arrays([column(df, f) for f in SCHEMA], schema=SCHEMA)

    out = DATA / "unified" / csv.parent.name / f"{csv.stem}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    print(f"{out.relative_to(DATA)}: {table.num_rows} rows")
