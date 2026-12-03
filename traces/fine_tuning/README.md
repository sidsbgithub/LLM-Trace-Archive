# Fine-tuning traces

```
raw_data/         original traces, not in git (created by download_raw_data.py)
  mlperf/            MLPerf Training results (only llama2_70b_lora is used)
  QLoRA-Experiment/  Hugging Face Trainer logs, one run per .log
  AcmeTrace/         GPU cluster job traces (jobs with type == SFT)
parser_scripts/   one parser per source + common.py
parsed_data/      CSV output per source, plus report.txt and parse.log
```

## Run

```
python3 download_raw_data.py # ~630 MB; skips sources already downloaded, --force re-downloads
cd parser_scripts
python3 parse_mlperf.py
python3 parse_qlora.py
python3 parse_acmetrace.py
```

Sources (each with its LICENSE file; the v4.1 repo has none):
[mlcommons/training_results_v4.0 / v4.1 / v5.0 / v5.1](https://github.com/mlcommons/training_results_v4.0)
(only `*/systems/` and `*/results/*/llama2_70b_lora/`),
[hibagus/QLoRA-Experiment](https://github.com/hibagus/QLoRA-Experiment) (`logfiles/*.log`),
[InternLM/AcmeTrace](https://github.com/InternLM/AcmeTrace) (`data/job_trace/*.csv`).

Each parser writes to `parsed_data/<source>/` and prints a report (files read/skipped, row counts,
columns). The report is saved as `report.txt` and warnings go to `parse.log`.

## Conventions

- One row per run/job; time series go in separate CSVs.
- `source_file` (path relative to `raw_data/`) is on every row.
- Timestamps are UTC ISO 8601. Columns ending in `_local` have no known timezone.
- Missing values are empty fields. Column names are not yet standardized.
- Outputs are gzip-compressed CSVs; `pd.read_csv("x.csv.gz", low_memory=False)` reads them directly.

## Parsed CSV columns

`<x>` stands for a group of columns; the full list per file is in `parsed_data/<source>/report.txt`.

| `mlperf_runs.csv.gz`<br>1,750 rows × 174 cols | `mlperf_events.csv.gz`<br>156,585 rows × 24 cols | `mlperf_power.csv.gz`<br>152,955 rows × 12 cols | `qlora_runs.csv.gz`<br>78 rows × 126 cols | `qlora_training_log.csv.gz`<br>10,423 rows × 70 cols | `qlora_flops_profile.csv.gz`<br>32 rows × 52 cols | `acmetrace_sft_jobs.csv.gz`<br>66,979 rows × 20 cols |
|---|---|---|---|---|---|---|
| `source_file` | `source_file` | `source_file` | `source_file` | `source_file` | `source_file` | `source_file` |
| `round` | `line_no` | `line_no` | `filename.<x>` | `line_no` | `line_no` | `source_line` |
| `submitter_dir` | `time_ms` | `time_ms` | `launcher` | `record_type` | `profile_index` | `cluster` |
| `system_dir` | `time_utc` | `time_utc` | `script` | `record_index` | `step` | `job_id` |
| `benchmark_dir` | `event_type` | `event_type` | `launcher_arg.<x>` | `loss` | `world size` | `user` |
| `run_id` | `key` | `key` | `arg.<x>` | `learning_rate` | `data parallel size` | `node_num` |
| `run_index` | `value` | `value` | `base_model_name` | `epoch` | `model parallel size` | `gpu_num` |
| `submission_<benchmark\|org\|division\|status\|platform>` | `value.<x>` | `result_source_file` | `base_model.<x>` | `eval_loss` | `batch size per GPU` | `cpu_num` |
| `seed` | `meta.<x>` | `device` | `adapter_attached.<x>` | `eval_runtime` | `params per gpu` | `mem_per_pod_GB` |
| `global_batch_size` |  | `meta.switch_id` | `before_training.<x>` | `eval_samples_per_second` | `params of model` | `shared_mem_per_pod` |
| `train_samples` |  | `meta.measurement_type` | `train_result.<x>` | `eval_steps_per_second` | `fwd MACs per GPU` | `type` |
| `eval_samples` |  | `meta.host` | `train_metrics.<x>` | `mmlu_loss` | `fwd flops per GPU` | `state` |
| `gradient_accumulation_steps` |  |  | `eval_metrics.<x>` | `mmlu_eval_accuracy` | `fwd flops of model` | `submit_time` |
| `opt_<x>` |  |  | `deepspeed.<x>` | `mmlu_eval_accuracy_<subject>` | `fwd latency` | `start_time` |
| `lora_rank` |  |  | `first_log_time_local` |  | `fwd FLOPS per GPU` | `end_time` |
| `lora_alpha` |  |  | `n_train_records` |  | `bwd latency` | `fail_time` |
| `target_accuracy` |  |  | `n_eval_records` |  | `bwd FLOPS per GPU` | `stop_time` |
| `cache_clear` |  |  | `n_mmlu_records` |  | `fwd+bwd FLOPS per GPU` | `duration` |
| `eval_accuracy` |  |  | `n_flops_profiles` |  | `step latency` | `queue` |
| `train_loss` |  |  | `status` |  | `iter latency` | `gpu_time` |
| `tflops_per_sec_per_gpu` |  |  | `error` |  | `FLOPS per GPU` |  |
| `tracked_stats.<x>` |  |  |  |  | `samples/second` |  |
| `run_stop` |  |  |  |  | `depth<N>.<x>` |  |
| `run_stop.<x>` |  |  |  |  |  |  |
| `<event>_time_utc` |  |  |  |  |  |  |
| `time_to_train_s` |  |  |  |  |  |  |
| `init_duration_s` |  |  |  |  |  |  |
| `<key>_count` |  |  |  |  |  |  |
| `n_mllog_events` |  |  |  |  |  |  |
| `n_malformed_lines` |  |  |  |  |  |  |
| `log_timing_<start\|end>_local` |  |  |  |  |  |  |
| `log_result.<x>` |  |  |  |  |  |  |
| `power_dir` |  |  |  |  |  |  |
| `n_power_files` |  |  |  |  |  |  |
| `total_power_kwh` |  |  |  |  |  |  |
| `system_json_file` |  |  |  |  |  |  |
| `system.<x>` |  |  |  |  |  |  |
| `scaling.scaling_factor` |  |  |  |  |  |  |
| `config.<x>` |  |  |  |  |  |  |
| `package_checker_params` |  |  |  |  |  |  |
