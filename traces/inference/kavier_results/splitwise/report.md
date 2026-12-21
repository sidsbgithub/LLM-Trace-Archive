# Splitwise scenario: A100 or H100 for Llama 2 70B?

Every request of the Splitwise traces (`azure-2023/code`, `azure-2023/conv`) simulated with Kavier on an A100 and an H100 (SXM, 80 GB).
Prices: $2.20 and $4.75 per GPU hour (Splitwise, Table I). Power of a busy GPU: 384 W and
671 W (Kavier).

**Compare the GPUs, do not use the latencies as predictions.** Kavier runs one request at a time on one GPU, without batching and
queueing, and does not check the memory: Llama 2 70B needs 140 GB in 16 bit, so at least two of these GPUs.

![What one token costs in each phase, simulated with Kavier. Every request of the trace runs alone on one GPU; time is the prefill or decode time of all requests divided by their input or output tokens. Energy is that time at Kavier's power of a busy GPU (384 W, 671 W), cost that time at the GPU's price per hour. Prefill: the H100 needs less of all three. Decode: the H100 is faster, but its higher power and price make a token cost more energy and money than on the A100. Kavier's decode time per token does not depend on the request, so both traces have the same decode values](gpu_per_phase.png)

*What one token costs in each phase, simulated with Kavier. Every request of the trace runs alone on one GPU; time is the prefill or decode time of all requests divided by their input or output tokens. Energy is that time at Kavier's power of a busy GPU (384 W, 671 W), cost that time at the GPU's price per hour. Prefill: the H100 needs less of all three. Decode: the H100 is faster, but its higher power and price make a token cost more energy and money than on the A100. Kavier's decode time per token does not depend on the request, so both traces have the same decode values*

## Best GPU per phase (Kavier)

| Trace | Phase | ms per token, A100 | H100 | Wh per 1M tokens, A100 | H100 | $ per 1M tokens, A100 | H100 | Faster | Less energy | Cheaper | Best (2 of 3) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| azure-2023/code | prefill | 1.51 | 0.484 | 161 | 90 | 0.92 | 0.64 | H100 | H100 | H100 | H100 |
| azure-2023/code | decode | 114 | 69.7 | 12,198 | 12,977 | 69.93 | 91.90 | H100 | A100 | A100 | A100 |
| azure-2023/conv | prefill | 1.52 | 0.494 | 162 | 92 | 0.93 | 0.65 | H100 | H100 | H100 | H100 |
| azure-2023/conv | decode | 114 | 69.7 | 12,198 | 12,977 | 69.93 | 91.90 | H100 | A100 | A100 | A100 |

All columns: [gpu_per_phase.csv](gpu_per_phase.csv)

## The same choice with measured speeds

| Trace | Phase | Measured ms, A100 | H100 | H100 / A100: time | H100 / A100: energy | H100 / A100: cost | Best (2 of 3) | Best with Kavier |
|---|---|---:|---:|---:|---:|---:|---|---|
| azure-2023/code | prefill | 185 | 95 | 0.51 | 0.90 | 1.11 | H100 | H100 |
| azure-2023/code | decode | 52 | 31 | 0.60 | 1.04 | 1.29 | A100 | A100 |
| azure-2023/conv | prefill | 155 | 84 | 0.54 | 0.95 | 1.17 | H100 | H100 |
| azure-2023/conv | decode | 40 | 28 | 0.70 | 1.22 | 1.51 | A100 | A100 |

All columns: [gpu_per_phase_measured.csv](gpu_per_phase_measured.csv)

![Kavier's simulated times next to the medians that the paper measured with Llama 70B (Table IV, no batching). Kavier runs the model on one GPU, the paper on a machine with 8 GPUs that splits every layer over them, so Kavier's absolute times are much longer on the A100: 10.0 to 12.0 times for the first token, 2.2 to 2.9 times between tokens. The choice of the GPU only uses how much faster the H100 is, and that is closer: 3.1 times (Kavier) and 1.8 to 1.9 times (measured) for the first token, 1.6 and 1.4 to 1.7 times between tokens](kavier_vs_measured.png)

*Kavier's simulated times next to the medians that the paper measured with Llama 70B (Table IV, no batching). Kavier runs the model on one GPU, the paper on a machine with 8 GPUs that splits every layer over them, so Kavier's absolute times are much longer on the A100: 10.0 to 12.0 times for the first token, 2.2 to 2.9 times between tokens. The choice of the GPU only uses how much faster the H100 is, and that is closer: 3.1 times (Kavier) and 1.8 to 1.9 times (measured) for the first token, 1.6 and 1.4 to 1.7 times between tokens*

Measured: median time to the first token (prefill) and between tokens (decode) of Llama 70B on machines with 8 GPUs (Splitwise, Table IV). The energy uses Kavier's power for both phases; the paper found that a decode draws less than that. For the decode of the code trace the paper prints a ratio of 0.70, but its own 52 and 31 ms give 0.60; the A100 wins with both.

![The four ways to combine the GPUs, simulated with Kavier on whole requests (lower is better). Prefill and decode of a request run on the GPU named for that phase; if the two differ, the request also waits for its KV cache to be copied at 25 GB/s. Latency: prefill, copy and decode of a request that runs alone. Energy and cost: GPU time of all requests at Kavier's power and the GPU's price, per 1,000 requests. Green: the best GPU of each phase combined](configurations.png)

*The four ways to combine the GPUs, simulated with Kavier on whole requests (lower is better). Prefill and decode of a request run on the GPU named for that phase; if the two differ, the request also waits for its KV cache to be copied at 25 GB/s. Latency: prefill, copy and decode of a request that runs alone. Energy and cost: GPU time of all requests at Kavier's power and the GPU's price, per 1,000 requests. Green: the best GPU of each phase combined*

## Whole requests

| Trace | GPUs | Median time to first token (s) | Median latency (s) | p99 latency (s) | Copy of the KV cache, median (ms) | Wh per 1000 requests | $ per 1000 requests | GPUs busy with prefill | GPUs busy with decode |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| azure-2023/code | A100 only | 2.22 | 4.47 | 31.66 | 0 | 669 | 3.84 | 7.9 | 8.2 |
| azure-2023/code | H100 only | 0.72 | 1.92 | 18.56 | 0 | 547 | 3.87 | 2.5 | 5.0 |
| azure-2023/code | H100 prefill, A100 decode | 0.72 | 2.57 | 29.64 | 19 | 525 | 3.26 | 2.5 | 8.2 |
| azure-2023/code | A100 prefill, H100 decode | 2.22 | 3.75 | 20.81 | 19 | 691 | 4.45 | 7.9 | 5.0 |
| azure-2023/conv | A100 only | 1.55 | 16.54 | 70.31 | 0 | 2,762 | 15.84 | 9.7 | 133.6 |
| azure-2023/conv | H100 only | 0.51 | 9.54 | 42.35 | 0 | 2,846 | 20.15 | 3.2 | 81.3 |
| azure-2023/conv | H100 prefill, A100 decode | 0.51 | 15.32 | 69.28 | 13 | 2,682 | 15.52 | 3.2 | 133.6 |
| azure-2023/conv | A100 prefill, H100 decode | 1.55 | 11.05 | 43.50 | 13 | 2,927 | 20.47 | 9.7 | 81.3 |

All columns: [configurations.csv](configurations.csv)

GPUs busy: average over the trace at its real arrival rate, with one request at a time per GPU. Batching lowers it a lot, above all for the decode.
