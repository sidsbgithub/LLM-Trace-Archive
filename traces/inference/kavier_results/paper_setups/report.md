# Every trace with the models and GPUs of its paper

Each trace simulated with Kavier, once for every model and GPU that the experiments of its paper use. Section: where the paper says so.

**How to read it**

- Kavier runs one request at a time on **one** GPU: no batching, no queueing, no splitting of a model over GPUs and no check of the
  memory. The papers use 1 to 8 GPUs per model (column GPUs in paper), so the times are not a prediction of their results.
- GPU hours: time to run all requests one after the other.
- Traces with block hashes use Kavier's prefix cache (10,000 prompts, shared by all requests). A hit compares the first
  1,024 tokens and skips the whole prefill, also the part that is new, so the saving is an upper estimate for these prefixes.
  The other traces run without a cache. For Copilot that overstates the prefill a lot, as most of its prompt tokens were cached.
- `azure-2025`: Kavier only has the language part of the models, not the image encoder. Llama 3.2 reads image tokens with cross-attention,
  but Kavier treats them like text, so its prefill is too long.
- `swissai`: the GPU of a request is not known. The platform has GH200 (production) and A100 (smaller workloads) nodes, so the trace is run
  once on each. `swissai/all` uses the model of each request; requests to models without a known architecture are skipped.
- A800, H20, GH200 and some models are not in Kavier's library. Their data is in `run_paper_setups.py` and `metadata/gpus.json`.

## All runs

| Trace | Model in paper | GPU | GPUs in paper | Section | Requests | Cache hits | Median prefill without a hit (s) | Median decode (s) | Median latency (s) | p99 latency (s) | GPU hours, prefill | without cache | GPU hours, decode |
|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| azure-2023/code | Llama2-70B | A100-SXM4-80GB | 8 | III | 8,819 | - | 2.22 | 1.49 | 4.47 | 31.7 | 7.6 | 7.6 | 7.8 |
| azure-2023/code | Llama2-70B | H100-SXM | 8 | III | 8,819 | - | 0.718 | 0.905 | 1.92 | 18.6 | 2.4 | 2.4 | 4.8 |
| azure-2023/code | BLOOM-176B | A100-SXM4-80GB | 8 | III | 8,819 | - | 5.55 | 3.74 | 11.2 | 79.6 | 18.9 | 18.9 | 19.7 |
| azure-2023/code | BLOOM-176B | H100-SXM | 8 | III | 8,819 | - | 1.77 | 2.28 | 4.79 | 46.6 | 6.0 | 6.0 | 12.0 |
| azure-2023/conv | Llama2-70B | A100-SXM4-80GB | 8 | III | 19,366 | - | 1.55 | 14.8 | 16.5 | 70.3 | 9.4 | 9.4 | 130.0 |
| azure-2023/conv | Llama2-70B | H100-SXM | 8 | III | 19,366 | - | 0.506 | 8.99 | 9.54 | 42.3 | 3.1 | 3.1 | 79.1 |
| azure-2023/conv | BLOOM-176B | A100-SXM4-80GB | 8 | III | 19,366 | - | 3.86 | 37.1 | 41.5 | 177 | 23.5 | 23.5 | 326.8 |
| azure-2023/conv | BLOOM-176B | H100-SXM | 8 | III | 19,366 | - | 1.24 | 22.6 | 24 | 106 | 7.5 | 7.5 | 198.9 |
| azure-2025/multimodal | Llama3.2-11B (language part: Llama 3.1 8B) | A100-SXM4-80GB | 4 | 5.1, Table 1 | 1,000,000 | - | 0.217 | 1.28 | 1.87 | 15.1 | 145.2 | 145.2 | 678.0 |
| azure-2025/multimodal | InternVL-2.5 26B (language part: InternLM 20B) | A100-SXM4-80GB | 8 | 5.1, Table 1 | 1,000,000 | - | 0.502 | 3.18 | 4.61 | 37.5 | 350.1 | 350.1 | 1,683 |
| ghcp-2026/coding-agent | Qwen3-32B | A100-SXM4-80GB | 4 | 9.2, C.2 | 9,045,973 | - | 39.9 | 9.38 | 58.2 | 410 | 122,866 | 122,866 | 73,135 |
| ghcp-2026/coding-agent | Qwen3-235B-A22B (FP8) | A100-SXM4-80GB | 8 | 9.2, C.2 | 9,045,973 | - | 26.7 | 3.15 | 33.9 | 174 | 82,431 | 82,431 | 24,527 |
| ghcp-2026/coding-agent | Qwen3-235B-A22B (precision not stated, FP8 assumed) | H200-SXM | 8 | 9.3, C.3 (simulator) | 9,045,973 | - | 8.45 | 1.34 | 11.3 | 65.5 | 26,048 | 26,048 | 10,419 |
| mooncake/conversation | dummy LLaMA3-70B | A800-SXM4-80GB | 8 | 5, 5.1 | 12,031 | 38.5% | 7.84 | 40.1 | 46.7 | 184 | 33.0 | 60.2 | 131.0 |
| mooncake/synthetic | dummy LLaMA3-70B | A800-SXM4-80GB | 8 | 5, 5.1 | 3,993 | 43.8% | 0.87 | 7.9 | 13.7 | 93 | 8.6 | 25.5 | 18.9 |
| mooncake/toolagent | dummy LLaMA3-70B | A800-SXM4-80GB | 8 | 5, 5.1 | 23,608 | 72.1% | 7.63 | 3.43 | 3.6 | 144 | 28.5 | 84.5 | 136.7 |
| qwen-bailian/coder | Qwen2-7B | A800-SXM4-80GB | 1 | 4.3 | 43,011 | 50.4% | 0.243 | 5.84 | 6.05 | 73.3 | 2.9 | 11.5 | 120.2 |
| qwen-bailian/coder | Llama2-13B | A800-SXM4-80GB | 1 | 4.3 | 43,011 | 50.4% | 0.398 | 9.97 | 10.3 | 125 | 4.9 | 19.4 | 205.2 |
| qwen-bailian/coder | Llama3-70B | A800-SXM4-80GB | 4 | 4.3 | 43,011 | 50.4% | 2.03 | 53.7 | 55.5 | 673 | 25.8 | 103.0 | 1,105 |
| qwen-bailian/thinking | Qwen2-7B | A800-SXM4-80GB | 1 | 4.3 | 10,812 | 46.6% | 0.213 | 20.7 | 21 | 432 | 1.0 | 2.4 | 136.5 |
| qwen-bailian/thinking | Llama2-13B | A800-SXM4-80GB | 1 | 4.3 | 10,812 | 46.6% | 0.345 | 35.4 | 35.9 | 737 | 1.7 | 4.0 | 233.0 |
| qwen-bailian/thinking | Llama3-70B | A800-SXM4-80GB | 4 | 4.3 | 10,812 | 46.6% | 1.75 | 191 | 193 | 3,971 | 9.0 | 21.5 | 1,255 |
| qwen-bailian/to-b | Qwen2-7B | A800-SXM4-80GB | 1 | 4.3 | 172,800 | 10.6% | 0.096 | 0.486 | 0.582 | 13.1 | 6.4 | 8.3 | 54.8 |
| qwen-bailian/to-b | Llama2-13B | A800-SXM4-80GB | 1 | 4.3 | 172,800 | 10.6% | 0.146 | 0.829 | 0.978 | 22.4 | 10.2 | 13.4 | 93.5 |
| qwen-bailian/to-b | Llama3-70B | A800-SXM4-80GB | 4 | 4.3 | 172,800 | 10.6% | 0.677 | 4.46 | 5.17 | 120 | 50.0 | 66.9 | 503.3 |
| qwen-bailian/to-c | Qwen2-7B | A800-SXM4-80GB | 1 | 4.3 | 43,058 | 27.8% | 0.147 | 4.68 | 4.86 | 20.6 | 2.3 | 4.8 | 64.1 |
| qwen-bailian/to-c | Llama2-13B | A800-SXM4-80GB | 1 | 4.3 | 43,058 | 27.8% | 0.234 | 7.98 | 8.28 | 35.2 | 3.7 | 8.0 | 109.4 |
| qwen-bailian/to-c | Llama3-70B | A800-SXM4-80GB | 4 | 4.3 | 43,058 | 27.8% | 1.15 | 43 | 44.5 | 190 | 19.1 | 42.0 | 589.2 |
| servegen/conversations | Qwen2.5-14B | A100-SXM4-80GB | 2 | 6.3 | 5,720 | - | 2.47 | 21.5 | 25.8 | 115 | 10.2 | 10.2 | 40.9 |
| servegen/conversations | Qwen2.5-72B | H20-96GB | 4 | 6.4 | 5,720 | - | 25.4 | 54 | 92.4 | 659 | 105.3 | 105.3 | 102.7 |
| servegen/offline-d | Qwen3-30B-A3B | H20-96GB | 8 | 4.4 | 49,986 | - | 0.0326 | 3.67 | 3.7 | 15.4 | 0.5 | 0.5 | 63.1 |
| servegen/offline-d | Qwen3-32B | H20-96GB | 8 | 4.4 | 49,986 | - | 0.108 | 40.1 | 40.3 | 168 | 2.3 | 2.3 | 690.2 |
| servegen/offline-d | Qwen3-32B | H100-SXM | 8 | 4.4 | 49,986 | - | 0.0374 | 47.9 | 48 | 201 | 0.6 | 0.6 | 824.1 |
| servegen/offline-e | Qwen3-30B-A3B | H20-96GB | 8 | 4.4 | 49,999 | - | 0.121 | 0.0125 | 0.133 | 0.134 | 1.7 | 1.7 | 0.2 |
| servegen/offline-e | Qwen3-32B | H20-96GB | 8 | 4.4 | 49,999 | - | 1.07 | 0.137 | 1.21 | 1.22 | 14.9 | 14.9 | 1.9 |
| servegen/offline-e | Qwen3-32B | H100-SXM | 8 | 4.4 | 49,999 | - | 0.181 | 0.163 | 0.345 | 0.346 | 2.5 | 2.5 | 2.3 |
| servegen/offline-f | Qwen3-30B-A3B | H20-96GB | 8 | 4.4 | 49,985 | - | 0.172 | 1.13 | 1.3 | 2.16 | 2.4 | 2.4 | 16.2 |
| servegen/offline-f | Qwen3-32B | H20-96GB | 8 | 4.4 | 49,985 | - | 1.64 | 12.4 | 14 | 23.3 | 23.1 | 23.1 | 176.9 |
| servegen/offline-f | Qwen3-32B | H100-SXM | 8 | 4.4 | 49,985 | - | 0.266 | 14.8 | 15 | 26.1 | 3.7 | 3.7 | 211.2 |
| swissai/all | the model of each request | GH200-96GB | - | 6, cluster setup | 12,556,882 | - | 0.235 | 4.59 | 5.07 | 55.9 | 1,140 | 1,140 | 27,931 |
| swissai/all | the model of each request | A100-SXM4-80GB | - | 6, cluster setup | 12,556,882 | - | 0.692 | 9 | 10.5 | 110 | 3,428 | 3,428 | 54,794 |
| swissai/qwen3-32b-buckets-sample | Qwen3-32B | GH200-96GB | - | 6, cluster setup | 1,918 | 0.0% | 0.0508 | 7.54 | 7.59 | 34 | 0.0 | 0.0 | 5.1 |
| swissai/qwen3-32b-buckets-sample | Qwen3-32B | A100-SXM4-80GB | - | 6, cluster setup | 1,918 | 0.0% | 0.107 | 14.8 | 14.9 | 66.6 | 0.1 | 0.1 | 10.0 |

All columns: [summary.csv](summary.csv)

Times of every request: `requests/<trace>/<model>_<gpu>.parquet`, not in git. Run the script to build them.
