"""Parse AcmeTrace GPU-cluster job traces, keeping fine-tuning jobs (type == "SFT").

Outputs (parsed_data/AcmeTrace/):
  acmetrace_sft_jobs.csv.gz  one row per SFT job, all original columns + cluster (from file name)
                             + source_file + source_line; timestamps converted to UTC.
"""
import re

import pandas as pd

from common import RAW_DIR, Report, rel, setup

SOURCE = "AcmeTrace"
JOB_TYPE = "SFT"
TIMESTAMP_RE = r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}"


def is_timestamp(col):
    """True for columns like submit_time ('2023-03-01 00:18:22+08:00'); False for gpu_time (a number)."""
    vals = col.dropna()
    if len(vals) == 0 or not pd.api.types.is_string_dtype(vals):
        return False
    return vals.str.match(TIMESTAMP_RE).mean() > 0.5


def to_utc(col):
    """'2023-03-01 00:18:22+08:00' -> '2023-02-28T16:18:22Z'; unparsable/missing -> empty."""
    ts = pd.to_datetime(col, utc=True, errors="coerce", format="mixed")
    return ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ").where(ts.notna(), None)


def parse_trace(path, report):
    bad_lines = []
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""],
                     on_bad_lines=lambda fields: bad_lines.append(fields) or None, engine="python")
    if bad_lines:
        report.problem(path, f"{len(bad_lines)} malformed line(s) skipped")
    if "type" not in df.columns:
        report.skip(path, "no 'type' column")
        return None
    df.insert(0, "source_file", rel(path))
    # 1-based raw line number (header = line 1); only exact if no malformed lines were skipped above
    df.insert(1, "source_line", df.index + 2)
    m = re.match(r"trace_(.+)\.csv$", path.name)
    df.insert(2, "cluster", m[1] if m else None)
    total = len(df)
    df = df[df["type"].str.strip().str.upper() == JOB_TYPE].copy()
    report.log.info(f"{rel(path)}: {len(df)} {JOB_TYPE} jobs out of {total}")

    for col in [c for c in df.columns if is_timestamp(df[c])]:
        raw = df[col]
        df[col] = to_utc(raw)
        n_bad = (raw.notna() & df[col].isna()).sum()
        if n_bad:
            report.problem(path, f"{n_bad} unparsable value(s) in {col} (left empty)")
    return df


def main():
    out_dir, log = setup(SOURCE)
    report = Report(SOURCE, out_dir, log)
    frames = []
    for path in sorted((RAW_DIR / SOURCE).rglob("*")):
        if not path.is_file() or path.name.startswith("LICENSE"):
            continue
        if path.suffix != ".csv":
            report.skip(path, "not a .csv file")
            continue
        try:
            df = parse_trace(path, report)
        except Exception as e:  # never crash on one bad file
            report.skip(path, f"unreadable: {type(e).__name__}: {e}")
            continue
        if df is not None:
            report.read()
            frames.append(df)

    jobs = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    report.write_csv(jobs, "acmetrace_sft_jobs.csv.gz")
    if len(jobs):
        for cluster, n in jobs["cluster"].value_counts().items():
            report.notes.append(f"{cluster}: {n} {JOB_TYPE} jobs")
    report.notes += [
        f"Only jobs with type == '{JOB_TYPE}' (fine-tuning) are kept; all columns are kept as in the raw CSV.",
        "Columns present in only one cluster's file (kalos: mem_per_pod_GB, shared_mem_per_pod, fail_time, "
        "stop_time) are empty for the other cluster.",
        "All *_time columns converted to UTC (seren is logged in +08:00, kalos in +00:00).",
        "user is kept: it is an anonymized cluster ID (e.g. 'u212a'), not a name or email.",
        "source_line is the 1-based line number in the raw CSV (header = line 1).",
        "No time-series data in this source.",
    ]
    report.finish()


if __name__ == "__main__":
    main()
