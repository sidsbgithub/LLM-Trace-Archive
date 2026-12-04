# Fine-tuning data

## Sources

| CSV | Original URL | Paper | License | Download date | Revision |
|-----|--------------|-------|---------|---------------|----------|
| acme_trace/acme_trace_kalos.csv | [InternLM/AcmeTrace](https://github.com/InternLM/AcmeTrace/blob/6d6ac9cd15f3b01151ac6ba00ecddd9156f0dc73/data/job_trace/trace_kalos.csv) | "Characterization of Large Language Model Development in the Datacenter", NSDI '24 ([arXiv:2403.07648](https://arxiv.org/abs/2403.07648)) | CC-BY-4.0 | 2026-12-04 | `6d6ac9c` |
| acme_trace/acme_trace_seren.csv | [InternLM/AcmeTrace](https://github.com/InternLM/AcmeTrace/blob/6d6ac9cd15f3b01151ac6ba00ecddd9156f0dc73/data/job_trace/trace_seren.csv) | "Characterization of Large Language Model Development in the Datacenter", NSDI '24 ([arXiv:2403.07648](https://arxiv.org/abs/2403.07648)) | CC-BY-4.0 | 2026-12-04 | `6d6ac9c` |
| mlperf/mlperf_v4.0_llama2_70b_lora.csv | [mlcommons/training_results_v4.0](https://github.com/mlcommons/training_results_v4.0) | "MLPerf Training Benchmark", MLSys 2020 ([arXiv:1910.01500](https://arxiv.org/abs/1910.01500)) | Apache-2.0 | 2026-12-04 | default branch (`--depth 1`, not pinned) |
| mlperf/mlperf_v4.1_llama2_70b_lora.csv | [mlcommons/training_results_v4.1](https://github.com/mlcommons/training_results_v4.1) | "MLPerf Training Benchmark", MLSys 2020 ([arXiv:1910.01500](https://arxiv.org/abs/1910.01500)) | None stated in repo | 2026-12-04 | default branch (`--depth 1`, not pinned) |
| mlperf/mlperf_v5.0_llama2_70b_lora.csv | [mlcommons/training_results_v5.0](https://github.com/mlcommons/training_results_v5.0) | "MLPerf Training Benchmark", MLSys 2020 ([arXiv:1910.01500](https://arxiv.org/abs/1910.01500)) | Apache-2.0 | 2026-12-04 | default branch (`--depth 1`, not pinned) |
| mlperf/mlperf_v5.1_llama2_70b_lora.csv | [mlcommons/training_results_v5.1](https://github.com/mlcommons/training_results_v5.1) | "MLPerf Training Benchmark", MLSys 2020 ([arXiv:1910.01500](https://arxiv.org/abs/1910.01500)) | Apache-2.0 | 2026-12-04 | default branch (`--depth 1`, not pinned) |
| mlperf/mlperf_v6.0_llama2_70b_lora.csv | [mlcommons/training_results_v6.0](https://github.com/mlcommons/training_results_v6.0) | "MLPerf Training Benchmark", MLSys 2020 ([arXiv:1910.01500](https://arxiv.org/abs/1910.01500)) | Apache-2.0 | 2026-12-04 | default branch (`--depth 1`, not pinned) |
| mlperf/mlperf_v6.1_llama2_70b_lora.csv | [mlcommons/training_results_v6.1](https://github.com/mlcommons/training_results_v6.1) | "MLPerf Training Benchmark", MLSys 2020 ([arXiv:1910.01500](https://arxiv.org/abs/1910.01500)) | Apache-2.0 | 2026-12-04 | default branch (`--depth 1`, not pinned) |
| power_trace/power_trace.csv | [systems-power-review/AI-power-trace-explorer](https://github.com/systems-power-review/AI-power-trace-explorer) (`LLM-Power-Trace-Representative-v2`, via the public Google Drive store) | "LLM-PowerTrace: A Dataset of Time-Resolved GPU Power Traces for AI Compute", preprint, under submission ([arXiv:2610.38315](https://arxiv.org/abs/2610.38315)) | CC-BY-4.0 (data, per paper and repo), Apache-2.0 (code) | 2026-12-04 | `main` at `e7d28b8` when checked; download revision not recorded |

## Trace Data format

Each normalized CSV is also stored as Parquet in `data/unified/<source>/<name>.parquet`, with one row per job. All files share the schema in `parquet/schema.py`. Regenerate them with `.venv/bin/python parquet/parquet.py`.

The fields are grouped into nested objects. The `workload` group uses Kavier's training-input field names, so its fields can be passed to Kavier as they are. A field is null where the trace does not record it. An optional group is null on a row where none of its fields are set.

| Group | Required | Fields |
|---|---|---|
| (top level) | yes | `source`, `trace`, `job_id`, `is_valid` |
| `workload` | yes | `model_name`, `method`, `gpu_model`, `tokens_per_sample`, `batch_size` (per GPU), `number_gpus` (per node), `number_nodes`, `total_gpus` |
| `training` | no | `workload_type`, `global_batch_size`, `grad_accum_steps`, `parallelism`, `precision`, `compute_dtype`, `quantization_bits`, `model_family`, `checkpoint_interval` |
| `scheduling` | no | `user`, `type`, `cpu_num`, `mem_per_pod_GB`, `shared_mem_per_pod`, `submit_time`, `queue_time` |
| `execution` | no | `run_id`, `state`, `start_time`, `end_time`, `fail_time`, `stop_time`, `train_runtime`, `init_time_s`, `gpu_time`, `duration_declared_min` |
| `energy` | no | `gpu_power_watts`, `energy_wh`, `mean`/`p95`/`p99`/`max_total_power_w`, `ramp_*`, `num_samples`, `num_gpus_observed`, `sampling_interval_*` |
| `benchmark` | no | `company`, `system_name`, `log_file`, `final_eval_accuracy`, `num_evals`, `samples_count_at_stop` |

The class diagram below shows every field with its type. `1` marks a required group and `0..1` an optional one.

```mermaid
classDiagram
    direction LR

    class Job {
        +string source
        +string trace
        +string job_id
        +bool is_valid
    }

    class Workload {
        +string model_name
        +string method
        +string gpu_model
        +int tokens_per_sample
        +int batch_size
        +int number_gpus
        +int number_nodes
        +int total_gpus
    }

    class Training {
        +string workload_type
        +int global_batch_size
        +int grad_accum_steps
        +string parallelism
        +string precision
        +string compute_dtype
        +int quantization_bits
        +string model_family
        +float checkpoint_interval
    }

    class Scheduling {
        +string user
        +string type
        +int cpu_num
        +float mem_per_pod_GB
        +float shared_mem_per_pod
        +timestamp submit_time
        +float queue_time
    }

    class Execution {
        +string run_id
        +string state
        +timestamp start_time
        +timestamp end_time
        +timestamp fail_time
        +timestamp stop_time
        +float train_runtime
        +float init_time_s
        +float gpu_time
        +float duration_declared_min
    }

    class Energy {
        +float gpu_power_watts
        +float energy_wh
        +float mean_total_power_w
        +float p95_total_power_w
        +float p99_total_power_w
        +float max_total_power_w
        +float ramp_up_p95_1s_w_per_s
        +float ramp_up_p99_1s_w_per_s
        +float ramp_down_p99_1s_w_per_s
        +float ramp_event_frequency_1s
        +int num_samples
        +int num_gpus_observed
        +float sampling_interval_declared_s
        +float sampling_interval_observed_median_s
        +float sampling_interval_observed_p95_s
    }

    class Benchmark {
        +string company
        +string system_name
        +string log_file
        +float final_eval_accuracy
        +int num_evals
        +int samples_count_at_stop
    }

    Job *-- "1" Workload : workload
    Job *-- "0..1" Training : training
    Job *-- "0..1" Scheduling : scheduling
    Job *-- "0..1" Execution : execution
    Job *-- "0..1" Energy : energy
    Job *-- "0..1" Benchmark : benchmark
```

Times are UTC timestamps, durations are in seconds and power is in watts. `number_gpus` is null for 11 ACME jobs whose GPUs are spread unevenly over nodes.

## Characterization

Regenerate the numbers and figures below with `.venv/bin/python characterize.py` (from this directory). All statistics are **medians** over runs with `is_valid == True`. Power is the run's mean total power divided by its GPU count (every run uses 4 GPUs on one node).

### Power trace: power draw by method, GPU and model size

215 valid runs out of 251: 57 models from 0.12B to 72.7B parameters, 3 fine-tuning methods (full, LoRA, QLoRA) and 4 GPU types. Model size is not in the trace; `PARAMS_B` in `characterize.py` maps each model to its total parameter count (all experts for MoE models).

![Median power per GPU by GPU and method](figures/power_by_gpu_method.png)

| GPU (TDP) | Full | LoRA | QLoRA | All | Mean / TDP | p99 / TDP |
|---|---|---|---|---|---|---|
| A100-80GB (400 W) | 122 W (n=8) | 132 W (13) | 145 W (14) | 132 W | 33% | 50% |
| L40S (350 W) | 141 W (2) | 156 W (3) | 152 W (9) | 153 W | 44% | 49% |
| H100-SXM (700 W) | 139 W (8) | 154 W (17) | 200 W (21) | 160 W | 23% | 34% |
| H200 SXM (700 W) | 145 W (39) | 177 W (37) | 213 W (44) | 181 W | 26% | 37% |
| **All GPUs** | **141 W** | **159 W** | **198 W** | | | |

![Power per GPU vs model size](figures/power_vs_model_size.png)

**Findings**

1. **Model size does not predict power draw.** Across a 586x range of model sizes, Spearman ρ between parameter count and power per GPU is 0.04 (p = 0.58). Within each GPU, |ρ| ≤ 0.12 except L40S (ρ = −0.35, n = 14, p = 0.22). Medians by size bin (<3B, 3–10B, 10–30B, >30B) stay within 128–132 W on A100 and within 151–156 W on L40S.
2. **Hardware and method explain power; size does not.** Size bin explains 3% of the variance in power per GPU, method 17%, GPU type 27%, and GPU and method together 52%. Adding size bin to GPU and method raises that only to 56%.
3. **Where size has any effect, it is small and its sign depends on the method.** Within a GPU and method, a 10x larger model shifts power by −15 to +10 W. Full fine-tuning and LoRA trend slightly down with size, and QLoRA trends slightly up (H200: ρ = −0.40, −0.44 and +0.46). Model size is not a reliable signal for capping or scheduling power.
4. **The method that saves the most memory draws the most power.** QLoRA draws a median of 198 W per GPU, 40% more than full fine-tuning (141 W), and LoRA sits between them (159 W). On H200, QLoRA draws 47% more than full fine-tuning (213 W vs 145 W). The likely cause is extra compute to dequantize the 4-bit weights on every forward and backward pass, so a smaller memory footprint does not mean lower power draw. The premium is largest in the runs that record 4-bit quantization (`quantization_bits = 4`, `parallelism = DP=1, TP=4, PP=1`): QLoRA draws 213 W there against 144 W for full fine-tuning. In the other collection campaign (`parallelism = TP (4 GPUs)`) the gap is 154 W against 138 W.
5. **Fine-tuning on one 4-GPU node leaves most of the power budget unused.** Median power is 23–44% of TDP, and even p99 power reaches only 34–50% of TDP. The 700 W H100 and H200 parts draw 160–181 W per GPU, only 1.2–1.4x the 400 W A100.
6. **Large models fail before they start rather than drawing more power.** Of the 36 runs filtered out as idle (shorter than 20 min and below 115 W per GPU), 22 are models over 30B parameters and 30 are on H200. All 141B and 235B runs fall in this group. A model that is too large shows up as a run that never starts, not as a run that draws more power.

**Actionable insights**

- **Provision power for fine-tuning by GPU type and method, not by model size.** A (GPU, method) lookup table such as the one above captures most of the explainable variance. Adding a size term buys about 4 points of R² at the cost of a parameter count the scheduler often does not have.
- **Oversubscribe power for 4-GPU fine-tuning racks.** With p99 power at no more than half of TDP, provisioning at nameplate strands more than half of the power capacity. Use measured p99 per (GPU, method) for rack and PDU budgets, and power-cap jobs (for example with `nvidia-smi -pl`) at around 50% of TDP with little expected performance loss.
- **Account for QLoRA's power premium.** Users choose QLoRA to fit on fewer or smaller GPUs, but on the same hardware it draws about 40% more power than full fine-tuning. Energy-aware schedulers and carbon accounting should charge it as such and not assume "lighter method, lighter load".
- **Weigh newer GPUs by energy to finish, not by power draw.** In this workload H100 and H200 draw only 20–40% more than A100 despite a 75% higher TDP. Their advantage has to come from finishing sooner, and power draw alone does not show it. Compare GPUs by energy per token or per job.
- **Check whether a fine-tuning job will fit before it is scheduled.** Large-model runs on 4 GPUs mostly sat idle and then stopped. A memory-feasibility check at admission (parameters × bytes per parameter for the method, against total GPU memory) would avoid wasting allocations and idle node-hours.

### ACME trace: failures happen early and cost little GPU time

66,979 SFT jobs (66,971 from Seren, 8 from Kalos), submitted between 2023-03-31 and 2023-08-16. The 25 `NODE_FAIL` jobs count as failed. GPU-hours = runtime × total GPUs.

![ACME SFT job runtime and GPU-hours by final state](figures/acme_failures.png)

| Final state | Jobs | Share of jobs | Median runtime | p90 runtime | Median GPUs | Share of GPU-hours |
|---|---|---|---|---|---|---|
| Completed | 39,355 | 59% | 5.1 min | 24 min | 8 | 58% |
| Failed | 19,380 | 29% | 0.5 min | 4.8 min | 2 | 9% |
| Cancelled | 5,583 | 8% | 1.9 min | 62 min | 8 | 32% |
| Preempted | 2,661 | 4% | 0.2 min | 3.2 min | 8 | 1% |

**Finding.** 29% of SFT jobs fail. 64% of failures end within 1 minute and 90% within 5 minutes, so failures waste only 9% of GPU-hours. Failed jobs are also small (median 2 GPUs against 8 for completed jobs), and single-GPU jobs fail most often (40%). The waste is concentrated in a few long failures: the 0.8% of failures that run longer than 1 hour account for 85% of the GPU-hours lost to failures. Cancelled jobs waste more than failures do: they are 8% of jobs but 32% of GPU-hours.

**Insight.** Run a short trial or health check before giving a job its full allocation. A 5-minute trial would catch 90% of failures, and the first 5 minutes of all jobs add up to only 6% of all GPU-hours, so running that window as a trial costs little. The rare late failures, which cost the most, need a different fix: checkpointing and automatic restart, so that a failure after hours of training loses only the time since the last checkpoint.

### ACME trace: arrivals follow a daily and weekly cycle

Submit times are converted to the clusters' local time (Asia/Shanghai, UTC+8). Submissions are very bursty: the median day has 30 jobs, the busiest has 8,302, the busiest 10% of days hold 55% of jobs, and one user submits 45% of all jobs. Raw job counts therefore mostly reflect a few sweeps, so the figure counts distinct users submitting in each hour, so that a user's burst counts once.

![ACME SFT submissions by hour of day and weekday](figures/acme_arrivals.png)

| Measure | Busiest / quietest hour | Night (00–08h) vs working hours (09–19h) | Weekend vs weekday |
|---|---|---|---|
| Users submitting | 15x (16h / 05h) | −79% | −44% (mean users per day) |
| Jobs | 22x (16h / 05h) | −60% | −77% (median jobs per day: 11 vs 47) |
| GPU-hours | 41x (22h / 06h) | −41% | −27% (median GPU-hours per day: 1,333 vs 1,826) |

**Finding.** Submissions peak in the afternoon and evening (14–20h) and fall to near zero between 03h and 08h. The quietest hour sees 15x fewer submitting users than the busiest and 22x fewer jobs. Working hours run late: submissions stay high until midnight, so the quiet window is the early morning, not the evening. On weekends, 44% fewer users submit, and the median day has 77% fewer jobs and 27% fewer GPU-hours than a weekday.

**Insight.** Fine-tuning jobs are short (median 5 minutes when completed) and are submitted in bursts by a few users, so most of them can be deferred. A scheduler that queues deferrable jobs into the 03–08h window and weekends would flatten the daily peak, and it could target low-carbon or low-price hours, since electricity carbon intensity and prices also vary by time of day. The 41x swing in GPU-hours submitted per hour shows how much headroom the quiet hours leave.

### MLPerf: hardware improves performance far more than software

Llama 2 70B LoRA time-to-train across six MLPerf Training rounds (v4.0–v6.1, about 6 months apart): 298 submissions of about 10 runs each. Each submission's time is the median of its runs, and each (round, GPU model, total GPUs) takes its best submission. 21 submissions repeat an earlier submission's run times exactly, 14 of them the same system resubmitted in a later round. Only the first copy is kept, since a repeat would otherwise count as "no software gain".

- **Software only:** the same GPU model at the same total GPU count in a later round.
- **Hardware:** the next GPU generation from the same vendor, in the same round and at the same total GPU count. The NVIDIA generations are A100 → Hopper (H100, H200, GH200) → Blackwell (B200, GB200) → Blackwell Ultra (B300, GB300) → Rubin; the AMD ones are MI300X/MI325X → MI350X/MI355X.

![MLPerf software vs hardware speedups](figures/mlperf_sw_vs_hw.png)

| Comparison | Pairs | Median speedup | IQR |
|---|---|---|---|
| Software, next round (~6 months) | 47 | 1.03x | 0.99–1.15x |
| Software, next round, same submitter | 53 | 1.08x | 1.01–1.21x |
| Software, two rounds (~1 year) | 25 | 1.11x | 1.01–1.25x |
| Software, GPU's first → second round | 21 | 1.13x | 1.04–1.22x |
| Software, later rounds | 26 | 1.00x | 0.96–1.04x |
| **Hardware, next GPU generation** | 63 | **2.06x** | 1.40–2.56x |

**Finding.** Software alone sped up the same job by 1.03x between rounds (1.11x over a year), compared with 2.06x from a newer GPU generation. Software does not improve performance about as much as new hardware does: at 1.11x per year, matching one hardware generation would take about seven years of software gains. The software gains are concentrated in a GPU's first round after launch (1.13x, for example B200 at 8 GPUs went from 12.5 to 7.6 min over four rounds and MI355X from 9.8 to 6.7 min over two). On mature GPUs software adds almost nothing: H200 at 8 GPUs stayed at 22–24 min across four rounds.

**Insight.** For fine-tuning throughput, upgrading GPU generations matters about an order of magnitude more than waiting for software. Expect a newly launched GPU to get roughly 10–25% faster through software over its first year, and plan capacity on its mature performance rather than its launch numbers. Benchmark and trace curators should also deduplicate resubmitted results: here they hid part of the real software trend (the median drops from 1.03x to 1.01x when they are kept).
