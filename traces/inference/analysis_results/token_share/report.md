# Input and output tokens

Share of the tokens that are input (prompt, with history) and output (generated). Requests without token counts are left out.
The share of a trace adds up all tokens, so long requests count more; the median request share gives every request the same weight.

![Share of input and output tokens in each trace (the number on the right is the output share)](token_share.png)

*Share of input and output tokens in each trace (the number on the right is the output share)*

## Tokens per trace

| Trace | Requests | Input tokens | Output tokens | Input | Output | Input, median request | Requests with more output than input |
|---|---:|---:|---:|---:|---:|---:|---:|
| azure-2023/code | 8,819 | 18,059,974 | 245,896 | 98.7% | 1.3% | 98.9% | 1.2% |
| azure-2023/conv | 19,366 | 22,361,870 | 4,088,665 | 84.5% | 15.5% | 78.2% | 4.6% |
| azure-2025/multimodal | 1,000,000 | 2,910,954,494 | 186,631,667 | 94.0% | 6.0% | 92.4% | 2.9% |
| ghcp-2026/coding-agent | 9,045,973 | 630,791,182,295 | 4,910,116,002 | 99.2% | 0.8% | 99.6% | 0.0% |
| mooncake/conversation | 12,031 | 144,793,823 | 4,122,048 | 97.2% | 2.8% | 96.3% | 0.1% |
| mooncake/synthetic | 3,993 | 61,194,628 | 595,432 | 99.0% | 1.0% | 99.1% | 22.5% |
| mooncake/toolagent | 23,608 | 202,940,084 | 4,299,817 | 97.9% | 2.1% | 99.4% | 0.1% |
| qwen-bailian/coder | 43,011 | 247,212,429 | 34,763,950 | 87.7% | 12.3% | 87.0% | 13.4% |
| qwen-bailian/thinking | 10,812 | 51,496,311 | 39,472,157 | 56.6% | 43.4% | 66.2% | 34.2% |
| qwen-bailian/to-b | 172,800 | 158,029,113 | 15,833,228 | 90.9% | 9.1% | 94.1% | 4.0% |
| qwen-bailian/to-c | 43,058 | 100,382,715 | 18,535,289 | 84.4% | 15.6% | 77.9% | 17.1% |
| servegen/conversations | 5,720 | 115,660,900 | 6,100,020 | 95.0% | 5.0% | 88.7% | 20.5% |
| servegen/offline-d | 49,986 | 4,817,900 | 90,902,641 | 5.0% | 95.0% | 4.1% | 95.5% |
| servegen/offline-e | 49,999 | 35,349,745 | 249,995 | 99.3% | 0.7% | 99.3% | 0.0% |
| servegen/offline-f | 49,985 | 55,384,581 | 23,292,762 | 70.4% | 29.6% | 70.8% | 0.3% |
| swissai/all | 12,585,693 | 11,801,780,618 | 3,505,759,640 | 77.1% | 22.9% | 86.9% | 9.7% |
| swissai/qwen3-32b-buckets-sample | 1,918 | 217,300 | 668,739 | 24.5% | 75.5% | 29.4% | 97.7% |

All columns: [token_share.csv](token_share.csv)
