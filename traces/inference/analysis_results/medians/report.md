# Medians

Median of each field, over the requests that have it. The latency only counts successful requests (or all, if the trace has no
status). The time between arrivals is the gap to the previous request of the trace. `-`: the trace does not have the field.

![Median (dot) and middle half of the requests (line, 25th to 75th percentile); log scale](medians.png)

*Median (dot) and middle half of the requests (line, 25th to 75th percentile); log scale*

## Medians per trace

| Trace | Requests | Input tokens | Output tokens | Cached tokens | Images | Max tokens | Latency (s) | Time between arrivals (s) | Requests per session |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| azure-2023/code | 8,819 | 1,469 | 13 | - | - | - | - | 0.0638 | - |
| azure-2023/conv | 19,366 | 1,020 | 129 | - | - | - | - | 0.118 | - |
| azure-2025/multimodal | 1,000,000 | 1,124 | 98 | - | 0.5 | - | - | 0.312 | - |
| ghcp-2026/coding-agent | 9,300,674 | 56,829 | 175 | 48,069 | - | - | 5.32 | 0.033 | 11 |
| mooncake/conversation | 12,031 | 6,909 | 350 | - | - | - | - | 0 | - |
| mooncake/synthetic | 3,993 | 11,587 | 69 | - | - | - | - | 0.175 | - |
| mooncake/toolagent | 23,608 | 6,346 | 30 | - | - | - | - | 0 | - |
| qwen-bailian/coder | 43,011 | 4,540 | 469 | - | - | - | - | 0.115 | 1 |
| qwen-bailian/thinking | 10,812 | 3,680 | 1,666 | - | - | - | - | 0.369 | 1 |
| qwen-bailian/to-b | 172,800 | 574 | 39 | - | - | - | - | 0.028 | 1 |
| qwen-bailian/to-c | 43,058 | 1,046 | 376 | - | - | - | - | 0.113 | 1 |
| servegen/conversations | 5,720 | 7,745 | 892 | - | - | - | - | 6.33 | 2 |
| servegen/offline-d | 49,986 | 56 | 1,468 | - | - | - | 16.7 | - | - |
| servegen/offline-e | 49,999 | 707 | 5 | - | - | - | 0.421 | - | - |
| servegen/offline-f | 49,985 | 1,090 | 452 | - | - | - | 19.3 | - | - |
| swissai/all | 16,329,237 | 712 | 87 | - | - | 500 | 5.24 | 0.018 | - |
| swissai/qwen3-32b-buckets-sample | 1,918 | 117 | 276 | - | - | - | 7.42 | 5.04 | - |

All columns: [medians.csv](medians.csv)
