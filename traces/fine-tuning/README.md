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

## Assumptions and calibration

### ACME trace

#### Assumptions

ACME Trace doesn't log model, method, sequence length or batch size, so the following are assumed:

- **Model** `llama-7b`, **method** `full` (only SFT jobs), **GPU** `NVIDIA-A100-SXM4-80GB`
- **Sequence length** 2048, **batch size** 4
- **GPUs per node** = `gpu_num // node_num`, **nodes** = `node_num`

Tokens and energy per job are estimates, not measurements: Kavier's tokens/s and GPU power × measured duration.

#### Calibration

- A100 and `full` method are calibrated
- `llama-7b` is not

### MLPerf

#### Assumptions
Following are assumed:

- **Model** `llama2-70b`, **method** `lora`, **sequence length** 8192 (fixed by the MLPerf benchmark)
- **Batch size per GPU** = global batch ÷ total GPUs
- **Tokens** = samples trained × 8192
- **Measured runtime** = MLPerf time-to-train (`runtime_s`)

#### Calibration

- Only `lora`, the A100-SXM4 and the L40S are calibrated
- `llama2-70b` and the other 14 GPUs are not

### LLM-PowerTrace

#### Assumptions
Only training runs. The trace logs model, method, GPU, sequence length, micro-batch size and GPU count. Following are assumed:

- **Nodes** = 1 (the trace has no node count)
- **Model and GPU names** are mapped to Kavier's names (e.g. `google/gemma-3-4b-it` → `gemma-3-4b-it`)

#### Calibration

- `full` and `lora` are calibrated; `qlora` is not
- A100-SXM4 and L40S are calibrated; H100-SXM and H200 SXM are not
- Only `mistral-7b-v0.1` is calibrated; the other models are not

### QLoRA experiment

#### Assumptions
Inputs come from each run's logged arguments. Following are assumed:

- **Sequence length** = `source_max_len` + `target_max_len` (528)
- **Model stand-ins**: Llama-2-7B and WizardLM-7B → `llama-7b`; Llama-2-70B and WizardLM-70B → `llama2-70b`
- **Method** `std` → `full`
- **Nodes** = 1

#### Calibration

- `full` and `lora` are calibrated; `qlora` (most runs) is not
- Neither GPU (`A100-80GB`, `L40`) is calibrated
- None of the models are calibrated

## Kavier catalog additions

### GPUs (`gpu.py`)

| GPU | Memory (GB) | Bandwidth (GB/s) | Dense FP16 (TFLOPS) | TDP (W) | Used by |
|---|--:|--:|--:|--:|---|
| B200-SXM | 180 | 8000 | 2250 | 1000 | MLPerf |
| B300-SXM | 288 | 8000 | 2250 | 1100 | MLPerf |
| GB200 | 186 | 8000 | 2500 | 1200 | MLPerf |
| GB300 | 288 | 8000 | 2500 | 1400 | MLPerf |
| GH200 | 144 | 4900 | 989 | 1000 | MLPerf |
| H200-NVL | 141 | 4800 | 836 | 600 | MLPerf |
| Rubin | 288 | 22000 | 4000 | 1800 | MLPerf |
| MI300X | 192 | 5300 | 1307 | 750 | MLPerf |
| MI325X | 256 | 6000 | 1307 | 1000 | MLPerf |
| MI350X | 288 | 8000 | 2307 | 1000 | MLPerf |
| MI355X | 288 | 8000 | 2516 | 1400 | MLPerf |
| Gaudi2 | 96 | 2450 | 432 | 600 | MLPerf |
| L40 | 48 | 864 | 181 | 300 | QLoRA experiment |

### LLMs (`llm.py`)

| Family | Models | Used by |
|---|---|---|
| DeepSeek | deepseek-llm-7b-chat, deepseek-llm-67b-chat, deepseek-moe-16b-chat | LLM-PowerTrace |
| Falcon | falcon-7b, falcon-40b | QLoRA experiment |
| Gemma | gemma-2b-it, gemma-7b-it, gemma-2-2b-it, gemma-2-9b-it, gemma-2-27b-it, gemma-3-270m-it, gemma-3-1b-it, gemma-3-4b-it, gemma-3-12b-it, gemma-3-27b-it, gemma-4-e2b-it, gemma-4-e4b-it, gemma-4-26b-a4b-it, gemma-4-31b-it | LLM-PowerTrace |
| GPT-2 | gpt2, gpt2-medium, gpt2-large, gpt2-xl | LLM-PowerTrace |
| EleutherAI | gpt-j-6b, gpt-neox-20b, pythia-6.9b | LLM-PowerTrace |
| Llama | llama-65b, llama-3.3-70b-instruct | QLoRA experiment, LLM-PowerTrace |
| Mistral | ministral-8b-instruct-2410, ministral-3-3b-instruct-2512, ministral-3-8b-instruct-2512, ministral-3-14b-instruct-2512, mistral-small-instruct-2409, mistral-small-24b-instruct-2501, mistral-small-3.2-24b-instruct-2506, mixtral-8x22b-instruct-v0.1 | LLM-PowerTrace |
| Qwen2 | qwen2-0.5b-instruct, qwen2-1.5b-instruct, qwen2-7b-instruct, qwen2-57b-a14b-instruct, qwen2-72b-instruct | LLM-PowerTrace |
| Qwen3 | qwen3-0.6b, qwen3-1.7b, qwen3-4b, qwen3-14b, qwen3-235b-a22b | LLM-PowerTrace |
