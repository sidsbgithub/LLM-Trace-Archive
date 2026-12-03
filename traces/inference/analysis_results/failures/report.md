# Failures

`error`: the request failed. `cancelled`: the user stopped it (only GitHub Copilot logs this); it does not count as an error.
The raw values behind each status are in `status_mapping` in `parsed_data/metadata/traces.json`.

## Failures per trace

| Trace | Requests | Errors | Error rate | Cancelled | Median latency, ok (s) | error (s) | cancelled (s) | Errors without token counts | ok without token counts |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ghcp-2026/coding-agent | 9,300,674 | 51,638 | 0.6% | 0.8% | 5.32 | 1.67 | 9.97 | 100.0% | 1.4% |
| swissai/all | 16,329,237 | 2,451,168 | 15.0% | 0.0% | 5.24 | 0.009 | - | 97.8% | 9.7% |
| swissai/qwen3-32b-buckets-sample | 1,918 | 0 | 0.0% | 0.0% | 7.42 | - | - | - | 0.0% |

All columns: [failures.csv](failures.csv)

No status in the source, so no failure statistics: azure-2023/code, azure-2023/conv, azure-2025/multimodal, mooncake/conversation, mooncake/synthetic, mooncake/toolagent, qwen-bailian/coder, qwen-bailian/thinking, qwen-bailian/to-b, qwen-bailian/to-c, servegen/conversations, servegen/offline-d, servegen/offline-e, servegen/offline-f.

![Share of the requests that failed or were cancelled (gaps: fewer than 100 requests)](failures_over_time.png)

*Share of the requests that failed or were cancelled (gaps: fewer than 100 requests)*

![Error rate of the 12 most used models (most used at the top)](failures_by_model.png)

*Error rate of the 12 most used models (most used at the top)*

## The 5 models with the most errors in each trace

| Trace | Model | Requests | Errors | Error rate | Cancelled | Share of all errors |
|---|---|---:|---:|---:|---:|---:|
| ghcp-2026/coding-agent | ghcp-2026/Model B | 1,313,698 | 9,278 | 0.7% | 0.6% | 18.0% |
| ghcp-2026/coding-agent | ghcp-2026/Model F | 848,677 | 8,216 | 1.0% | 0.9% | 15.9% |
| ghcp-2026/coding-agent | ghcp-2026/Model A | 2,396,479 | 8,189 | 0.3% | 0.7% | 15.9% |
| ghcp-2026/coding-agent | ghcp-2026/Model E | 766,557 | 4,776 | 0.6% | 0.5% | 9.2% |
| ghcp-2026/coding-agent | ghcp-2026/Model D | 762,603 | 4,445 | 0.6% | 0.5% | 8.6% |
| swissai/all | Qwen/Qwen3-32B | 4,949,821 | 955,384 | 19.3% | 0.0% | 39.0% |
| swissai/all | meta-llama/Llama-3.3-70B-Instruct | 7,800,555 | 677,669 | 8.7% | 0.0% | 27.6% |
| swissai/all | swissai/apertus3-8b-6.3T-sft | 177,805 | 162,522 | 91.4% | 0.0% | 6.6% |
| swissai/all | Qwen/Qwen3-Next-80B-A3B-Instruct | 344,809 | 148,043 | 42.9% | 0.0% | 6.0% |
| swissai/all | meta-llama/Meta-Llama-3.1-70B-Instruct | 516,208 | 85,965 | 16.7% | 0.0% | 3.5% |

All columns: [failures_top_models.csv](failures_top_models.csv)

Every model: [failures_by_model_ghcp-2026.csv](failures_by_model_ghcp-2026.csv), [failures_by_model_swissai.csv](failures_by_model_swissai.csv)

## By initiator of the call

| Trace | Initiator | Requests | Errors | Error rate | Cancelled | Share of all errors |
|---|---|---:|---:|---:|---:|---:|
| ghcp-2026/coding-agent | agent | 8,155,285 | 18,500 | 0.2% | 0.7% | 35.8% |
| ghcp-2026/coding-agent | user | 1,128,972 | 31,719 | 2.8% | 1.7% | 61.4% |

All columns: [failures_by_initiator.csv](failures_by_initiator.csv)

## Errors per session

| Trace | Sessions | Sessions with an error | Errors per affected session, median | Sessions with only errors | Errors in the worst 1 % of the sessions |
|---|---:|---:|---:|---:|---:|
| ghcp-2026/coding-agent | 300,749 | 8.6% | 1 | 2.4% | 34.7% |

All columns: [failures_by_session.csv](failures_by_session.csv)
