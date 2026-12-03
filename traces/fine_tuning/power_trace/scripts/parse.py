from os import path
from pathlib import Path

import pandas as pd
from pandas._libs.tslibs import fields
import pyarrow as pa
import pyarrow.parquet as pq

SOURCE_COLUMNS = [
    "run_id",
    "workload_type",
    "source_family",
    "model",
    "method",
    "gpu_type",
    "gpu_count",
    "sequence_length",
    "global_batch_size",
    "microbatch_size",
    "grad_accum_steps",
    "checkpoint_interval",
    "parallelism",
    "duration_observed_s",
    "sampling_interval_observed_median_s",
    "mean_total_power_w",
    "p95_total_power_w",
    "p99_total_power_w",
    "max_total_power_w",
    "total_energy_wh",
    "ramp_up_p99_1s_w_per_s",
    "num_samples",
    "num_gpus_observed",
    "power_aggregation",
    "quality_status",
    "logging_method"
]

SCHEMA_VERSION = "1"

WORKLOAD = pa.struct([
    pa.field("model", pa.string()),
    pa.field("gpu", pa.string()),
    pa.field("method", pa.string()),
    pa.field("batch_size", pa.int64()),
    pa.field("seq_len", pa.int64()),
    pa.field("num_gpus", pa.int32()),
])

TRAINING = pa.struct([
    pa.field("workload_type", pa.string()),
    pa.field("global_batch_size", pa.int64()),
    pa.field("microbatch_size", pa.int64()),
    pa.field("grad_accum_steps", pa.int32()),
    pa.field("parallelism", pa.string()),
])

EXECUTION = pa.struct([
    pa.field("duration_observed_s", pa.float64()),
    pa.field("sampling_interval_observed_median_s", pa.float64()),
])

TELEMETRY = pa.struct([
    pa.field("mean_total_power_w", pa.float64()),
    pa.field("p95_total_power_w", pa.float64()),
    pa.field("p99_total_power_w", pa.float64()),
    pa.field("max_total_power_w", pa.float64()),
    pa.field("total_energy_wh", pa.float64()),
    pa.field("ramp_up_p99_1s_w_per_s", pa.float64()),
    pa.field("num_samples", pa.int64()),
    pa.field("num_gpus_observed", pa.int32()),
    pa.field("power_aggregation", pa.string()),
])

QUALITY = pa.struct([
    pa.field("source_family", pa.string()),
    pa.field("quality_status", pa.string()),
    pa.field("logging_method", pa.string()),
])

PARQUET_SCHEMA = pa.schema([
    pa.field("schema_version", pa.string()),
    pa.field("trace_id", pa.string()),
    pa.field("workload", WORKLOAD),
    pa.field("training", TRAINING),
    pa.field("execution", EXECUTION),
    pa.field("telemetry", TELEMETRY),
    pa.field("quality", QUALITY),
])

def convert(input_path, output_path):
    df = pd.read_csv(input_path)

    workload = pa.StructArray.from_arrays([
        pa.array(df["model"], type=pa.string()),
        pa.array(df["gpu_type"], type=pa.string()),
        pa.array(df["method"], type=pa.string()),
        pa.array(df["microbatch_size"], type=pa.int64()), # TODO: check if global_batch_size
        pa.array(df["sequence_length"], type=pa.int64()),
        pa.array(df["gpu_count"], type=pa.int32()),
    ], fields=list(WORKLOAD))

    training = pa.StructArray.from_arrays([
        pa.array(df["workload_type"], type=pa.string()),
        pa.array(df["global_batch_size"], type=pa.int64()),
        pa.array(df["microbatch_size"], type=pa.int64()),
        pa.array(df["grad_accum_steps"], type=pa.int32()),
        pa.array(df["parallelism"], type=pa.string()),
    ], fields=list(TRAINING))

    execution = pa.StructArray.from_arrays([
        pa.array(df["duration_observed_s"], pa.float64()),
        pa.array(df["sampling_interval_observed_median_s"], pa.float64()),
    ], fields=list(EXECUTION))

    telemetry = pa.StructArray.from_arrays([
        pa.array(df["mean_total_power_w"], pa.float64()),
        pa.array(df["p95_total_power_w"], pa.float64()),
        pa.array(df["p99_total_power_w"], pa.float64()),
        pa.array(df["max_total_power_w"], pa.float64()),
        pa.array(df["total_energy_wh"], pa.float64()),
        pa.array(df["ramp_up_p99_1s_w_per_s"], pa.float64()),
        pa.array(df["num_samples"], pa.int64()),
        pa.array(df["num_gpus_observed"], pa.int32()),
        pa.array(df["power_aggregation"], pa.string()),
    ], fields=list(TELEMETRY))

    quality = pa.StructArray.from_arrays([
        pa.array(df["source_family"], pa.string()),
        pa.array(df["quality_status"], pa.string()),
        pa.array(df["logging_method"], pa.string()),
    ], fields=list(QUALITY))

    table = pa.Table.from_arrays([
        pa.array([SCHEMA_VERSION] * len(df)),
        pa.array(df["run_id"], type=pa.string()),
        workload,
        training,
        execution,
        telemetry,
        quality,
    ], schema=PARQUET_SCHEMA)

    pq.write_table(table, output_path)


if __name__ == "__main__":
    convert(
        Path(__file__).parent.parent / "data" / "power-trace-raw.csv",
        Path(__file__).parent.parent / "data" / "power-trace.parquet",
    )
