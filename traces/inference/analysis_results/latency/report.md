# Is a long latency due to the input or the output tokens?

Only traces with a latency; only successful requests (all, if the trace has no status).

- **Explained by input / output**: how much of the differences in latency between requests goes along with each token count (R² of a
  regression on ranks within each model, split fairly between the two). The rest has other causes, such as queueing, batching or
  hardware, which the traces do not record. It is a correlation, not a measurement of the prefill and decode times.
- **Main cause**: the token count that explains at least twice as much as the other one; `neither` if both together explain less
  than 10 %.
- **Long vs short**: median latency of the 20 % longest divided by that of the 20 % shortest, with the other count held at a typical
  value (middle 20 %).
- **uncached input**: GitHub Copilot logs the tokens that came from the prefix cache; only the others need a prefill.

![What the differences in latency between requests go along with](latency_causes.png)

*What the differences in latency between requests go along with*

## Cause of the latency per trace

| Trace | Requests | Median latency (s) | Main cause | Explained by input | Explained by output | Long vs short input | Long vs short output |
|---|---:|---:|---|---:|---:|---:|---:|
| ghcp-2026/coding-agent | 9,045,867 | 5.33 | output | 5.6% | 58.8% | 1.36x | 5.02x |
| ghcp-2026/coding-agent (uncached input) | 9,045,699 | 5.33 | output | 3.4% | 58.4% | 1.22x | 4.68x |
| servegen/offline-d | 49,986 | 16.7 | output | 2.9% | 58.1% | 1.04x | 15.73x |
| servegen/offline-e | 49,999 | 0.421 | neither | 0.0% | 0.0% | 1.00x | - |
| servegen/offline-f | 49,985 | 19.3 | neither | 0.9% | 5.9% | 1.25x | 1.45x |
| swissai/all | 12,518,020 | 6.67 | output | 17.8% | 56.9% | 5.86x | 9.05x |
| swissai/qwen3-32b-buckets-sample | 1,918 | 7.42 | output | 5.1% | 89.9% | - | - |

All columns: [latency_causes.csv](latency_causes.csv)

## The slowest 10 % of the requests compared with the others (median tokens)

| Trace | Slowest 10 % start at (s) | Input, slowest 10 % | Input, others | Output, slowest 10 % | Output, others |
|---|---:|---:|---:|---:|---:|
| ghcp-2026/coding-agent | 18.2 | 74,101 | 54,946 | 2,015 | 158 |
| ghcp-2026/coding-agent (uncached input) | 18.2 | 2,513 | 1,101 | 2,015 | 158 |
| servegen/offline-d | 72.7 | 63 | 55 | 3,926 | 1,294 |
| servegen/offline-e | 1.19 | 707 | 707 | 5 | 5 |
| servegen/offline-f | 46.9 | 1,108 | 1,090 | 479 | 449 |
| swissai/all | 22 | 1,330 | 625 | 739 | 76 |
| swissai/qwen3-32b-buckets-sample | 22.6 | 23 | 120 | 740 | 263 |

All columns: [slowest_requests.csv](slowest_requests.csv)

![Median latency by input and output length. Darker upwards: output matters; darker to the right: input matters. Cells with fewer than 100 requests are empty; every panel has its own colour scale. The other traces are left out, because their requests are too similar](latency_by_tokens.png)

*Median latency by input and output length. Darker upwards: output matters; darker to the right: input matters. Cells with fewer than 100 requests are empty; every panel has its own colour scale. The other traces are left out, because their requests are too similar*

## Cause of the latency for the 8 most used models

| Trace | Model | Requests | Median latency (s) | Main cause | Explained by input | Explained by output | Long vs short input | Long vs short output |
|---|---|---:|---:|---|---:|---:|---:|---:|
| ghcp-2026/coding-agent | Model A | 2,371,071 | 5.33 | output | 4.8% | 61.1% | 1.34x | 5.43x |
| ghcp-2026/coding-agent | Model B | 1,295,950 | 5.17 | output | 7.9% | 59.2% | 1.35x | 3.88x |
| ghcp-2026/coding-agent | Model C | 965,038 | 5.35 | output | 7.1% | 52.7% | 1.37x | 3.71x |
| ghcp-2026/coding-agent | Model F | 829,387 | 4.85 | output | 4.1% | 65.1% | 1.48x | 6.70x |
| ghcp-2026/coding-agent | Model E | 757,744 | 3.75 | output | 7.2% | 48.0% | 1.38x | 3.24x |
| ghcp-2026/coding-agent | Model D | 753,969 | 5.89 | output | 7.1% | 58.1% | 1.56x | 5.56x |
| ghcp-2026/coding-agent | Model H | 429,386 | 7.35 | output | 1.6% | 81.8% | 1.18x | 9.26x |
| ghcp-2026/coding-agent | Model I | 394,919 | 7.13 | output | 5.6% | 54.8% | 1.46x | 5.63x |
| swissai/all | meta-llama/Llama-3.3-70B-Instruct | 7,025,750 | 2.37 | output | 23.8% | 56.4% | 8.06x | 7.94x |
| swissai/all | Qwen/Qwen3-32B | 3,990,676 | 11.6 | output | 16.0% | 51.1% | 1.27x | 2.79x |
| swissai/all | meta-llama/Meta-Llama-3.1-70B-Instruct | 424,090 | 0.295 | output | 4.6% | 66.4% | 31.07x | - |
| swissai/all | Qwen/Qwen3-Next-80B-A3B-Instruct | 196,766 | 27.3 | output | 4.1% | 68.3% | 1.15x | 5.31x |
| swissai/all | Qwen/Qwen2.5-VL-72B-Instruct | 178,055 | 26.7 | output | 12.6% | 79.6% | 1.12x | 9.48x |
| swissai/all | Apertus-8B-Instruct | 158,722 | 1.92 | output | 0.6% | 94.9% | - | 1.46x |
| swissai/all | Apertus-70B-Instruct | 68,640 | 4.58 | output | 3.2% | 76.6% | 1.01x | 2.42x |
| swissai/all | apertus3-70b-15T-sft | 49,390 | 2.33 | output | 20.4% | 75.3% | 1.05x | 1125.65x |

All columns: [latency_causes_by_model.csv](latency_causes_by_model.csv)
