# KV cache hits

Simulated prefix cache for the traces with hashed prompts. The requests go one after the other to one cache that starts empty.

- **LRU**: evicts the block not used for the longest time (what vLLM and SGLang do). **LFU**: the block used the fewest times.
  **FIFO**: the block that entered first. **optimal**: the block needed again the latest; it knows the future, so no policy can do better.
- **Time to live**: no size limit, but a block leaves when it was not used for that time.
- **Cached prompt tokens**: tokens found in the cache / all prompt tokens.
- **Cache size** is in tokens, because the bytes depend on the model. Llama 3 70B in 16 bit needs 320 KiB per token, so 1M tokens
  are about 330 GB.

Only prompts enter the cache: answers are not hashed in the traces, they count from the next prompt that contains them. A real
server reaches a bit less, because requests overlap in time and the load is spread over several machines.

![Share of the prompt tokens found in the cache, by size and policy. The lines lie on top of each other where a trace fits into the cache](hits_by_cache_size.png)

*Share of the prompt tokens found in the cache, by size and policy. The lines lie on top of each other where a trace fits into the cache*

## Cached prompt tokens by cache size and policy

| Trace | Cache size (tokens) | LRU | LFU | FIFO | optimal |
|---|---:|---:|---:|---:|---:|
| mooncake/conversation | 100K | 4.3% | 4.6% | 3.9% | 9.1% |
| mooncake/conversation | 300K | 4.3% | 4.6% | 4.2% | 15.1% |
| mooncake/conversation | 1M | 5.4% | 6.0% | 5.3% | 25.8% |
| mooncake/conversation | 3M | 13.9% | 9.9% | 12.7% | 36.0% |
| mooncake/conversation | 10M | 29.1% | 21.1% | 26.1% | 37.4% |
| mooncake/conversation | 30M | 36.6% | 35.9% | 34.8% | 37.4% |
| mooncake/conversation | 100M | 37.4% | 37.4% | 37.4% | 37.4% |
| mooncake/synthetic | 100K | 1.7% | 0.5% | 1.7% | 11.8% |
| mooncake/synthetic | 300K | 5.5% | 1.6% | 5.1% | 21.9% |
| mooncake/synthetic | 1M | 14.5% | 9.5% | 14.4% | 38.3% |
| mooncake/synthetic | 3M | 31.5% | 24.7% | 30.7% | 56.0% |
| mooncake/synthetic | 10M | 57.7% | 59.9% | 53.5% | 65.1% |
| mooncake/synthetic | 30M | 65.1% | 65.1% | 65.1% | 65.1% |
| mooncake/synthetic | 100M | 65.1% | 65.1% | 65.1% | 65.1% |
| mooncake/toolagent | 100K | 33.7% | 35.2% | 29.6% | 38.2% |
| mooncake/toolagent | 300K | 35.0% | 35.3% | 32.7% | 42.6% |
| mooncake/toolagent | 1M | 35.9% | 36.3% | 34.9% | 50.3% |
| mooncake/toolagent | 3M | 42.1% | 39.1% | 41.1% | 57.1% |
| mooncake/toolagent | 10M | 52.9% | 47.0% | 50.6% | 57.1% |
| mooncake/toolagent | 30M | 57.0% | 56.9% | 55.8% | 57.1% |
| mooncake/toolagent | 100M | 57.1% | 57.1% | 57.1% | 57.1% |
| qwen-bailian/coder | 100K | 23.2% | 23.6% | 14.0% | 40.5% |
| qwen-bailian/coder | 300K | 34.6% | 26.5% | 24.9% | 48.6% |
| qwen-bailian/coder | 1M | 41.9% | 29.0% | 35.8% | 58.3% |
| qwen-bailian/coder | 3M | 52.4% | 33.8% | 47.7% | 64.8% |
| qwen-bailian/coder | 10M | 61.5% | 43.6% | 57.7% | 66.5% |
| qwen-bailian/coder | 30M | 65.5% | 64.4% | 63.8% | 66.5% |
| qwen-bailian/coder | 100M | 66.5% | 66.5% | 66.5% | 66.5% |
| qwen-bailian/thinking | 100K | 29.5% | 2.6% | 24.4% | 41.7% |
| qwen-bailian/thinking | 300K | 37.2% | 4.0% | 32.8% | 45.7% |
| qwen-bailian/thinking | 1M | 42.2% | 26.9% | 38.7% | 46.2% |
| qwen-bailian/thinking | 3M | 44.8% | 43.3% | 43.2% | 46.2% |
| qwen-bailian/thinking | 10M | 45.9% | 45.9% | 45.3% | 46.2% |
| qwen-bailian/thinking | 30M | 46.2% | 46.2% | 46.2% | 46.2% |
| qwen-bailian/thinking | 100M | 46.2% | 46.2% | 46.2% | 46.2% |
| qwen-bailian/to-b | 100K | 32.0% | 42.1% | 27.9% | 48.3% |
| qwen-bailian/to-b | 300K | 41.6% | 46.5% | 36.4% | 52.4% |
| qwen-bailian/to-b | 1M | 48.2% | 51.6% | 44.0% | 53.8% |
| qwen-bailian/to-b | 3M | 51.3% | 52.8% | 48.6% | 53.8% |
| qwen-bailian/to-b | 10M | 53.0% | 53.4% | 51.5% | 53.8% |
| qwen-bailian/to-b | 30M | 53.6% | 53.7% | 53.0% | 53.8% |
| qwen-bailian/to-b | 100M | 53.8% | 53.8% | 53.8% | 53.8% |
| qwen-bailian/to-c | 100K | 13.8% | 15.0% | 12.5% | 26.3% |
| qwen-bailian/to-c | 300K | 16.0% | 15.7% | 15.0% | 37.8% |
| qwen-bailian/to-c | 1M | 28.5% | 17.5% | 25.6% | 51.4% |
| qwen-bailian/to-c | 3M | 46.0% | 22.3% | 40.2% | 57.7% |
| qwen-bailian/to-c | 10M | 56.1% | 37.5% | 52.2% | 58.0% |
| qwen-bailian/to-c | 30M | 58.0% | 57.9% | 57.6% | 58.0% |
| qwen-bailian/to-c | 100M | 58.0% | 58.0% | 58.0% | 58.0% |
| swissai/qwen3-32b-buckets-sample | 100K | 38.3% | 38.3% | 38.2% | 38.3% |
| swissai/qwen3-32b-buckets-sample | 300K | 38.3% | 38.3% | 38.3% | 38.3% |
| swissai/qwen3-32b-buckets-sample | 1M | 38.3% | 38.3% | 38.3% | 38.3% |
| swissai/qwen3-32b-buckets-sample | 3M | 38.3% | 38.3% | 38.3% | 38.3% |
| swissai/qwen3-32b-buckets-sample | 10M | 38.3% | 38.3% | 38.3% | 38.3% |
| swissai/qwen3-32b-buckets-sample | 30M | 38.3% | 38.3% | 38.3% | 38.3% |
| swissai/qwen3-32b-buckets-sample | 100M | 38.3% | 38.3% | 38.3% | 38.3% |

All columns: [hits_by_cache_size.csv](hits_by_cache_size.csv)

With the share of requests that have a hit and the hit share of the median request: [hits_by_cache_size_all.csv](hits_by_cache_size_all.csv)

![Share of the prompt tokens found in a cache without size limit, by time to live](hits_by_ttl.png)

*Share of the prompt tokens found in a cache without size limit, by time to live*

## Cached prompt tokens by time to live

| Trace | 1 min | 5 min | 15 min | 30 min | 60 min | Never expires |
|---|---:|---:|---:|---:|---:|---:|
| mooncake/conversation | 10.5% | 29.3% | 36.2% | 37.1% | 37.4% | 37.4% |
| mooncake/synthetic | 32.8% | 59.5% | 65.1% | 65.1% | 65.1% | 65.1% |
| mooncake/toolagent | 39.5% | 52.9% | 56.9% | 57.0% | 57.1% | 57.1% |
| qwen-bailian/coder | 44.1% | 57.3% | 63.0% | 65.0% | 66.2% | 66.5% |
| qwen-bailian/thinking | 37.8% | 43.1% | 45.1% | 45.9% | 46.1% | 46.2% |
| qwen-bailian/to-b | 47.3% | 51.5% | 53.0% | 53.4% | 53.7% | 53.8% |
| qwen-bailian/to-c | 23.5% | 46.4% | 54.8% | 57.2% | 57.9% | 58.0% |
| swissai/qwen3-32b-buckets-sample | 35.9% | 37.6% | 37.8% | 38.0% | 38.0% | 38.3% |

All columns: [hits_by_ttl.csv](hits_by_ttl.csv)

## Unlimited cache: the most that can be reused

| Trace | Requests | Length of the trace (min) | Distinct prompt tokens | Cached prompt tokens | if only the own session is reused | Requests with a hit | Cached share, median request |
|---|---:|---:|---:|---:|---:|---:|---:|
| mooncake/conversation | 12,031 | 59 | 90,695,412 | 37.4% | - | 100.0% | 36.3% |
| mooncake/synthetic | 3,993 | 17 | 21,341,967 | 65.1% | - | 44.6% | 0.0% |
| mooncake/toolagent | 23,608 | 59 | 87,141,305 | 57.1% | - | 100.0% | 82.0% |
| qwen-bailian/coder | 43,011 | 120 | 82,922,957 | 66.5% | 31.3% | 99.6% | 58.7% |
| qwen-bailian/thinking | 10,812 | 120 | 27,682,944 | 46.2% | 15.1% | 92.1% | 79.7% |
| qwen-bailian/to-b | 172,800 | 120 | 72,994,665 | 53.8% | 0.0% | 98.7% | 67.6% |
| qwen-bailian/to-c | 43,058 | 120 | 42,188,087 | 58.0% | 48.9% | 99.5% | 67.0% |
| swissai/qwen3-32b-buckets-sample | 1,918 | 413 | 134,132 | 38.3% | - | 88.6% | 37.2% |

All columns: [hits_unlimited.csv](hits_unlimited.csv)

Not simulated: servegen/conversations (the hashes cover only 0.8% of the prompt tokens).

## Observed in production

| Trace | Requests of | Requests | Cached prompt tokens | Requests with a hit | Cached share, median request | Cached tokens, median |
|---|---|---:|---:|---:|---:|---:|
| ghcp-2026/coding-agent | all requests | 9,045,772 | 85.7% | 93.8% | 97.6% | 48,069 |
| ghcp-2026/coding-agent | first call of a session | 266,285 | 14.6% | 38.3% | 0.0% | 0 |
| ghcp-2026/coding-agent | later calls of a session | 8,779,487 | 87.0% | 95.5% | 97.7% | 49,739 |
| ghcp-2026/coding-agent | initiator: user | 1,061,670 | 48.0% | 65.6% | 38.4% | 8,909 |
| ghcp-2026/coding-agent | initiator: agent | 7,984,102 | 90.5% | 97.6% | 97.9% | 51,889 |

All columns: [hits_observed.csv](hits_observed.csv)
