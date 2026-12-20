"""Convert the converted AcmeTrace CSV to the unified fine-tuning format (see README) as parquet."""

import pandas as pd

from schema import CONVERTED, write

STATES = {"COMPLETED": "ok", "FAILED": "error", "NODE_FAIL": "error", "CANCELLED": "cancelled", "PREEMPTED": "cancelled"}

df = pd.read_csv(CONVERTED / "acme_trace/acme_trace_seren.csv")
write(df, "acme_trace", "acme_trace_seren", job_id=df["job_id"], execution={
    "state": df["state"].map(STATES).fillna("unknown"),
    "submit_time": df["submit_time"],
    "start_time": df["start_time"],
    "end_time": df["end_time"],
    "queue_time_s": df["queue"],
    "runtime_s": df["duration"],
})
