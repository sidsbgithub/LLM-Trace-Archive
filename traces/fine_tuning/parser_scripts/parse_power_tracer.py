"""Convert the Power Tracer run summary CSV to the fine-tuning JSONL schema.

Reads ``raw_data/power-tracer-full.csv`` (or ``power_tracer.csv``) and writes
one JSON object per run to ``parsed_data/Power-Tracer/power_tracer.jsonl``.
"""
import csv
import json

from common import RAW_DIR, Report, rel, setup

SOURCE = "Power-Tracer"
OUTPUT = "power_tracer.jsonl"
SCHEMA_VERSION = "1.0"

# CSV column -> JSON object and field name. The schema groups columns for
# readability while preserving the source values and their numeric types.
FIELDS = {
    "trace_metadata": ("run_id", "workload_type", "source_family"),
    "workload": ("model", "method", "sequence_length", "global_batch_size",
                 "microbatch_size", "grad_accum_steps", "checkpoint_interval"),
    "infrastructure": ("gpu_type", "gpu_count", "num_gpus_observed", "parallelism"),
    "execution": ("duration_observed_s", "sampling_interval_observed_median_s", "num_samples"),
    "resource_metrics": ("power_aggregation", "mean_total_power_w", "p95_total_power_w",
                         "p99_total_power_w", "max_total_power_w", "total_energy_wh",
                         "ramp_up_p99_1s_w_per_s"),
    "data_quality": ("quality_status", "logging_method"),
}
NUMERIC_FIELDS = {
    "sequence_length", "global_batch_size", "microbatch_size", "grad_accum_steps",
    "checkpoint_interval", "gpu_count", "num_gpus_observed", "duration_observed_s",
    "sampling_interval_observed_median_s", "num_samples", "mean_total_power_w",
    "p95_total_power_w", "p99_total_power_w", "max_total_power_w", "total_energy_wh",
    "ramp_up_p99_1s_w_per_s",
}
INT_FIELDS = {
    "sequence_length", "global_batch_size", "microbatch_size", "grad_accum_steps",
    "checkpoint_interval", "gpu_count", "num_gpus_observed", "num_samples",
}


def convert(value, field):
    """Convert a CSV value to its schema type; blank and 'Not reported' -> null."""
    value = value.strip()
    if not value or value.casefold() in {"not reported", "null", "none", "na", "n/a"}:
        return None
    if field not in NUMERIC_FIELDS:
        return value
    try:
        number = float(value)
        return int(number) if field in INT_FIELDS and number.is_integer() else number
    except ValueError:
        return None


def make_record(row):
    record = {"schema_version": SCHEMA_VERSION}
    for section, fields in FIELDS.items():
        record[section] = {field: convert(row.get(field, ""), field) for field in fields}
    return record


def main():
    out_dir, log = setup(SOURCE)
    report = Report(SOURCE, out_dir, log)
    candidates = [RAW_DIR / "power-tracer-full.csv", RAW_DIR / "power_tracer.csv"]
    paths = [path for path in candidates if path.is_file()]
    if not paths:
        # Accept the same filenames nested under a source directory.
        paths = sorted(path for path in RAW_DIR.rglob("*.csv")
                       if path.name in {"power-tracer-full.csv", "power_tracer.csv"})

    rows = []
    expected = {field for fields in FIELDS.values() for field in fields}
    for path in paths:
        try:
            with path.open("r", newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames is None:
                    report.skip(path, "empty CSV or missing header")
                    continue
                missing = expected - set(reader.fieldnames)
                if missing:
                    report.skip(path, "missing required columns: " + ", ".join(sorted(missing)))
                    continue
                file_rows = 0
                for line_no, row in enumerate(reader, 2):
                    if None in row:
                        report.problem(path, f"line {line_no}: extra CSV fields; row skipped")
                        continue
                    rows.append(make_record(row))
                    file_rows += 1
                report.read()
                log.info("%s: converted %d runs", rel(path), file_rows)
        except (OSError, UnicodeError, csv.Error) as exc:
            report.skip(path, f"unreadable: {type(exc).__name__}: {exc}")

    output = out_dir / OUTPUT
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    report.outputs[OUTPUT] = (len(rows), ["one nested JSON object per run"])
    log.info("wrote %s: %d records", OUTPUT, len(rows))
    report.notes.append("Blank or unreported source values are represented as JSON null.")
    report.finish()


if __name__ == "__main__":
    main()
