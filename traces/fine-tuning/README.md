# Fine-tuning data

## Source

| Dataset | Paper | Data source | License | Revision |
|---|---|---|---|---|
| ACME trace (Kalos, Seren) | "Characterization of Large Language Model Development in the Datacenter", NSDI '24 ([arXiv:2403.07648](https://arxiv.org/abs/2403.07648)) | [InternLM/AcmeTrace](https://github.com/InternLM/AcmeTrace) | CC-BY-4.0 | `6d6ac9c` |
| MLPerf Llama 2 70B LoRA (v4.0) | "MLPerf Training Benchmark", MLSys 2020 ([arXiv:1910.01500](https://arxiv.org/abs/1910.01500)) | [mlcommons/training_results_v4.0](https://github.com/mlcommons/training_results_v4.0) | Apache-2.0 | `6fe9543` |
| MLPerf Llama 2 70B LoRA (v4.1) | same | [mlcommons/training_results_v4.1](https://github.com/mlcommons/training_results_v4.1) | None stated in repo | `b87b9e3` |
| MLPerf Llama 2 70B LoRA (v5.0) | same | [mlcommons/training_results_v5.0](https://github.com/mlcommons/training_results_v5.0) | Apache-2.0 | `d7e703f` |
| MLPerf Llama 2 70B LoRA (v5.1) | same | [mlcommons/training_results_v5.1](https://github.com/mlcommons/training_results_v5.1) | Apache-2.0 | `441d65f` |
| MLPerf Llama 2 70B LoRA (v6.0) | same | [mlcommons/training_results_v6.0](https://github.com/mlcommons/training_results_v6.0) | Apache-2.0 | `eabf23a` |
| MLPerf Llama 2 70B LoRA (v6.1) | same | [mlcommons/training_results_v6.1](https://github.com/mlcommons/training_results_v6.1) | Apache-2.0 | `d5458b9` |
| QLoRA experiment | "Large Language Model Fine-tuning with Low-Rank Adaptation: A Performance Exploration", ICPE '25 | [hibagus/QLoRA-Experiment](https://github.com/hibagus/QLoRA-Experiment) | MIT | `52554fc` |
| LLM-PowerTrace | "LLM-PowerTrace: A Dataset of Time-Resolved GPU Power Traces for AI Compute", preprint ([arXiv:2610.38315](https://arxiv.org/abs/2610.38315)) | [systems-power-review/AI-power-trace-explorer](https://github.com/systems-power-review/AI-power-trace-explorer) | CC-BY-4.0 (data), Apache-2.0 (code) | `e7d28b8` (`main` when checked; download revision not recorded) |

## Unified format

```mermaid
classDiagram
    direction LR

    class Job {
        +string source
        +string trace
        +string job_id
    }

    class Workload {
        <<Kavier input, required>>
        +string model_name
        +string method
        +string gpu_model
        +int tokens_per_sample
        +int batch_size
        +int number_gpus
        +int number_nodes
    }

    class Training {
        +int total_tokens
        +int grad_accum_steps
        +int global_batch_size
        +string precision
    }

    class Execution {
        +string state
        +timestamp submit_time
        +timestamp start_time
        +timestamp end_time
        +float queue_time_s
        +float runtime_s
    }

    class Energy {
        +float energy_wh
        +float mean_power_w
        +float max_power_w
    }

    Job *-- "1" Workload : workload
    Job *-- "0..1" Training : training
    Job *-- "0..1" Execution : execution
    Job *-- "0..1" Energy : energy
```

| Class | ACME (Seren) | MLPerf | LLM-PowerTrace | QLoRA experiment |
|---|:-:|:-:|:-:|:-:|
| Job | ✓ | ✓ | ✓ | ✓ |
| Workload | ✓ | ✓ | ✓ | ✓ |
| Training | | ✓ | ✓ | ✓ |
| Execution | ✓ | ✓ | ✓ | ✓ |
| Energy | | | ✓ | |
