# Analysis of the inference traces

Written by `analysis_scripts/run_all.py`. `-`: the trace does not have the data.

| Trace | Requests | Input tokens | Output tokens | Median input | Median output | Median latency (s) | Long latency due to | Cache hits, LRU 1M tokens | optimal 1M | unlimited | observed | Error rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| azure-2023/code | 8,819 | 98.7% | 1.3% | 1,469 | 13 | - | - | - | - | - | - | - |
| azure-2023/conv | 19,366 | 84.5% | 15.5% | 1,020 | 129 | - | - | - | - | - | - | - |
| azure-2025/multimodal | 1,000,000 | 94.0% | 6.0% | 1,124 | 98 | - | - | - | - | - | - | - |
| ghcp-2026/coding-agent | 9,300,674 | 99.2% | 0.8% | 56,829 | 175 | 5.32 | output | - | - | - | 85.7% | 0.6% |
| mooncake/conversation | 12,031 | 97.2% | 2.8% | 6,909 | 350 | - | - | 5.4% | 25.8% | 37.4% | - | - |
| mooncake/synthetic | 3,993 | 99.0% | 1.0% | 11,587 | 69 | - | - | 14.5% | 38.3% | 65.1% | - | - |
| mooncake/toolagent | 23,608 | 97.9% | 2.1% | 6,346 | 30 | - | - | 35.9% | 50.3% | 57.1% | - | - |
| qwen-bailian/coder | 43,011 | 87.7% | 12.3% | 4,540 | 469 | - | - | 41.9% | 58.3% | 66.5% | - | - |
| qwen-bailian/thinking | 10,812 | 56.6% | 43.4% | 3,680 | 1,666 | - | - | 42.2% | 46.2% | 46.2% | - | - |
| qwen-bailian/to-b | 172,800 | 90.9% | 9.1% | 574 | 39 | - | - | 48.2% | 53.8% | 53.8% | - | - |
| qwen-bailian/to-c | 43,058 | 84.4% | 15.6% | 1,046 | 376 | - | - | 28.5% | 51.4% | 58.0% | - | - |
| servegen/conversations | 5,720 | 95.0% | 5.0% | 7,745 | 892 | - | - | - | - | - | - | - |
| servegen/offline-d | 49,986 | 5.0% | 95.0% | 56 | 1,468 | 16.7 | output | - | - | - | - | - |
| servegen/offline-e | 49,999 | 99.3% | 0.7% | 707 | 5 | 0.421 | neither | - | - | - | - | - |
| servegen/offline-f | 49,985 | 70.4% | 29.6% | 1,090 | 452 | 19.3 | neither | - | - | - | - | - |
| swissai/all | 16,329,237 | 77.1% | 22.9% | 712 | 87 | 5.24 | output | - | - | - | - | 15.0% |
| swissai/qwen3-32b-buckets-sample | 1,918 | 24.5% | 75.5% | 117 | 276 | 7.42 | output | 38.3% | 38.3% | 38.3% | - | 0.0% |

- [token_share](token_share/report.md): share of input and output tokens
- [medians](medians/report.md): medians of every trace
- [latency](latency/report.md): is a long latency due to the input or the output tokens
- [kv_cache](kv_cache/report.md): cache hits for different KV cache policies
- [failures](failures/report.md): failed and cancelled requests
