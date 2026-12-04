"""Fine-tuning trace schema: one row per job, fields grouped into nested objects.

Required: the id fields and the ``workload`` group, which holds Kavier's training input under
Kavier's field names (its values may be null where a trace does not record them).
Optional: every other group; a group is null on a row where none of its fields are set.
"""

import pyarrow as pa

STR, INT, FLOAT, BOOL = pa.string(), pa.int64(), pa.float64(), pa.bool_()
TS = pa.timestamp("s", tz="UTC")


def group(name, fields, required=False):
    return pa.field(name, pa.struct(fields), nullable=not required)


SCHEMA = pa.schema([
    pa.field("source", STR, nullable=False),  # acme_trace, mlperf, power_trace
    pa.field("trace", STR, nullable=False),  # normalized CSV name
    pa.field("job_id", STR, nullable=False),
    pa.field("is_valid", BOOL, nullable=False),
    group("workload", [  # Kavier training input
        ("model_name", STR),
        ("method", STR),
        ("gpu_model", STR),
        ("tokens_per_sample", INT),
        ("batch_size", INT),  # per GPU
        ("number_gpus", INT),  # per node
        ("number_nodes", INT),
        ("total_gpus", INT),
    ], required=True),
    group("training", [
        ("workload_type", STR),
        ("global_batch_size", INT),
        ("grad_accum_steps", INT),
        ("parallelism", STR),
        ("precision", STR),
        ("compute_dtype", STR),
        ("quantization_bits", INT),
        ("model_family", STR),
        ("checkpoint_interval", FLOAT),
    ]),
    group("scheduling", [
        ("user", STR),
        ("type", STR),
        ("cpu_num", INT),
        ("mem_per_pod_GB", FLOAT),
        ("shared_mem_per_pod", FLOAT),
        ("submit_time", TS),
        ("queue_time", FLOAT),  # s
    ]),
    group("execution", [
        ("run_id", STR),
        ("state", STR),
        ("start_time", TS),
        ("end_time", TS),
        ("fail_time", TS),
        ("stop_time", TS),
        ("train_runtime", FLOAT),  # s
        ("init_time_s", FLOAT),
        ("gpu_time", FLOAT),  # GPU-s
        ("duration_declared_min", FLOAT),
    ]),
    group("energy", [
        ("gpu_power_watts", FLOAT),  # mean W per GPU
        ("energy_wh", FLOAT),
        ("mean_total_power_w", FLOAT),
        ("p95_total_power_w", FLOAT),
        ("p99_total_power_w", FLOAT),
        ("max_total_power_w", FLOAT),
        ("ramp_up_p95_1s_w_per_s", FLOAT),
        ("ramp_up_p99_1s_w_per_s", FLOAT),
        ("ramp_down_p99_1s_w_per_s", FLOAT),
        ("ramp_event_frequency_1s", FLOAT),
        ("num_samples", INT),  # telemetry samples
        ("num_gpus_observed", INT),
        ("sampling_interval_declared_s", FLOAT),
        ("sampling_interval_observed_median_s", FLOAT),
        ("sampling_interval_observed_p95_s", FLOAT),
    ]),
    group("benchmark", [
        ("company", STR),
        ("system_name", STR),
        ("log_file", STR),
        ("final_eval_accuracy", FLOAT),
        ("num_evals", INT),
        ("samples_count_at_stop", INT),
    ]),
])
