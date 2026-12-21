# Inference traces

LLM inference traces from 7 sources, converted to one format: one parquet file per trace, one row per LLM request.

```
download_scripts/  one script per source + common.py; they fill raw_data/
raw_data/          original files, not in git
parser_scripts/    one parser per source + common.py (schema, row rule, writer, metadata)
parsed_data/       <source>/<trace>.parquet and metadata/*.json
kavier_scripts/    to_kavier.py: parsed_data/ -> kavier_data/; run_paper_setups.py: every trace in Kavier with the models and GPUs of
                   its paper; splitwise_scenario.py: a GPU choice simulated with Kavier
kavier_data/       the same traces as input files for Kavier, not in git
kavier_results/    results of run_paper_setups.py and splitwise_scenario.py
analysis_scripts/  one script per topic + common.py; they read parsed_data/
analysis_results/  tables (CSV, Markdown) and charts (PNG); start with README.md
```

## Run

```
pip install -r requirements.txt                 # not needed for the downloads; tested with Python 3.12
cd download_scripts
python3 download_all.py                         # ~11 GB; or one source: python3 download_mooncake.py
python3 download_servegen.py conversations      # or only some traces of a source
cd ../parser_scripts
python3 parse_all.py                            # ~2 minutes; or one source: python3 parse_mooncake.py [trace ...]
python3 fetch_model_specs.py                    # model architectures from Hugging Face, for metadata/models.json
```

Downloads continue after an interruption, skip files that are already there and check every file against a pinned sha256.

Not in git: `parsed_data/ghcp-2026/` (208 MB, over GitHub's limit of 100 MB) and `parsed_data/swissai/` (licence unclear: **do not
redistribute** the raw or the parsed files). Build them with the scripts.

## Columns

Every file has the same 21 columns. A value the source does not have is null; nothing is made up.

| Column | Type | Meaning |
|---|---|---|
| `trace_id` | text | `<source>/<trace>`, the key in `metadata/traces.json` |
| `request_index` | int | 0 to n-1 in arrival order; in the submitted order for batch jobs without arrival times |
| `num_input_tokens`, `num_output_tokens` | int | whole prompt (with history); generated tokens |
| `arrival_s` | float | seconds since the start of the trace (`start_time_utc` in the metadata, if known) |
| `gpu_id`, `model_id` | text | keys in `gpus.json` and `models.json`; null if the trace has only one (then it is in `traces.json`) or it is unknown |
| `session_id`, `turn_id` | int | conversation; turn within it, from 0. Null if the source has no sessions |
| `parent_request_index` | int | `request_index` of the previous turn, where the source links the turns |
| `call_id` | int | LLM call within the turn of an agent, from 0 |
| `initiator` | text | who caused the call: `user` or `agent` |
| `num_cached_tokens` | int | input tokens served from the prefix cache |
| `status` | text | `ok`, `error`, `cancelled`, `unknown`; null if the source has no status |
| `image_count` | int | images in the request |
| `hashed_input`, `hashed_output` | list of int | hashes of token blocks; block size is `tokens_per_hash_block` in the metadata |
| `input_text` | text | prompt text (no trace has it so far) |
| `latency_s` | float | end-to-end time; completion time = `arrival_s + latency_s` |
| `max_tokens` | int | output limit set by the client |
| `input_type` | text | type as logged (`text`, `image`, `api`, `coder`, ...) |

Rules:

- **Rows without token counts** are kept only if they have a status, otherwise dropped. They exist in `ghcp-2026/coding-agent` and
  `swissai/all`. Simulators need both counts, so filter first: `df.dropna(subset=["num_input_tokens", "num_output_tokens"])`.
- **IDs are integers.** Integer IDs of the source are kept; hashed IDs (Copilot) and missing ones (ServeGen conversations) are replaced
  by positions. `turn_id` starts at 0 everywhere (Qwen's raw `turn` starts at 1).
- **Model and GPU** are only filled if the source states them. What a paper used for its own experiments is in `description`.

## Traces

| Trace | Requests | Mean input | Mean output | Optional columns with data |
|---|---:|---:|---:|---|
| `azure-2023/code` | 8,819 | 2,048 | 28 | arrival |
| `azure-2023/conv` | 19,366 | 1,155 | 211 | arrival |
| `azure-2025/multimodal` | 1,000,000 | 2,911 | 187 | arrival, image count |
| `ghcp-2026/coding-agent` | 9,300,674 | 69,732 | 543 | arrival, model, session, turn, call, initiator, cached tokens, status, latency |
| `mooncake/conversation` | 12,031 | 12,035 | 343 | arrival, hashed input |
| `mooncake/toolagent` | 23,608 | 8,596 | 182 | arrival, hashed input |
| `mooncake/synthetic` | 3,993 | 15,325 | 149 | arrival, hashed input |
| `qwen-bailian/to-c` | 43,058 | 2,331 | 430 | arrival, session, turn, parent, hashed input, input type |
| `qwen-bailian/to-b` | 172,800 | 915 | 92 | arrival, session, turn, hashed input, input type |
| `qwen-bailian/thinking` | 10,812 | 4,763 | 3,651 | arrival, session, turn, parent, hashed input, input type |
| `qwen-bailian/coder` | 43,011 | 5,748 | 808 | arrival, session, turn, parent, hashed input, input type |
| `servegen/conversations` | 5,720 | 20,220 | 1,066 | arrival, session, turn, hashed input and output |
| `servegen/offline-a`, `-b`, `-c` | 0 | | | dropped: the source has no output lengths and no status |
| `servegen/offline-d` | 49,986 | 96 | 1,819 | latency, input type |
| `servegen/offline-e` | 49,999 | 707 | 5 | latency, input type |
| `servegen/offline-f` | 49,985 | 1,108 | 466 | latency, input type |
| `swissai/all` | 16,329,237 | 939 | 279 | arrival, model, status, latency, max tokens |
| `swissai/qwen3-32b-buckets-sample` | 1,918 | 113 | 349 | arrival, status, latency, hashed input (model: Qwen/Qwen3-32B) |

Read `known_issues` in `metadata/traces.json` before using a trace. The ones that are easiest to get wrong:

- Mooncake `conversation` and `toolagent` overlap: 10,938 of the 12,031 conversation requests are also in `toolagent`.
- `swissai/qwen3-32b-buckets-sample` is the first 1 MB of a file, not a random sample, and its requests are also in `swissai/all`.
- Qwen `to-c` and `to-b` hash each block on its own; in Mooncake and in Qwen `thinking` and `coder` an ID also depends on all earlier blocks.
- ServeGen `conversations` only has hashes for part of each prompt, so prefix caching cannot be simulated from them.
- Azure 2023 has no time zone; `start_time_utc` assumes UTC.

## Metadata (`parsed_data/metadata/`)

| File | One entry per | Content |
|---|---|---|
| `sources.json` | source | name, paper, venue, link, repository, licence |
| `traces.json` | trace | source, GPU, model, start time, description, known issues, rows read / kept / dropped and why, status mapping, error rates, tokens per hash block, percentiles, share of filled rows per column |
| `models.json` | `model_id` | name and the architecture fields Kavier needs, with their origin (`spec_source`); null for anonymized, proprietary and unknown models |
| `gpus.json` | GPU | the hardware fields Kavier needs. Only the GPUs of the Swiss AI clusters: no trace says which GPU served a request |

## Kavier input (`kavier_data/`)

```
cd kavier_scripts
python3 to_kavier.py                            # every trace, ~10 seconds; or: python3 to_kavier.py mooncake qwen-bailian/to-c
kavier inference --trace ../kavier_data/qwen-bailian/to-c.parquet --llm llama3-8b --gpu A100-80GB --max_cached_prompts 10000
```

The files only have the columns that `kavier inference` reads, with the requests in the same order:

| Column | Content | Traces |
|---|---|---|
| `num_input_tokens`, `num_output_tokens` | as in `parsed_data/`; requests without these counts are left out | all |
| `session_id` | as in `parsed_data/` | Copilot, Qwen, ServeGen conversations |
| `input_tokens` | each hash ID repeated once per token of its block (`[7, 9]` with 16-token blocks and 20 tokens: 16 x 7, 4 x 9) | Mooncake, Qwen, Swiss AI bucket sample |
| `output_tokens` | the same for the output hashes | ServeGen conversations |

- `input_tokens` are not real token IDs; they only show which requests start with the same tokens. ServeGen conversations has none: its
  hashes cover 0.8% of the prompts, and Kavier would count cache hits that the data does not support.
- Kavier ignores arrival times: it simulates the requests one by one, in file order.
- The prefix cache depends on two options. `--max_cached_prompts` is 10 by default, so almost nothing is reused (Mooncake `conversation`:
  0.01% hits, with 10,000 prompts 38%). `--cache_scope` is `session` by default; use `global` to also share prefixes between sessions
  (Qwen `to-b` has one request per session, so it only has hits with `global`).
- A hit only compares the first `--prefix_cache_min_tokens` (1,024) tokens, but skips the prefill of the whole prompt.

## Every trace with the setup of its paper (`kavier_results/paper_setups/`)

```
git submodule update --init                     # once: Kavier is in external/kavier
cd kavier_scripts
python3 to_kavier.py                            # once: builds kavier_data/
python3 run_paper_setups.py                     # every trace, ~2 minutes; or: python3 run_paper_setups.py mooncake qwen-bailian/to-c
```

Runs each trace with every model and GPU that the experiments of its paper use:

| Traces | Models | GPUs |
|---|---|---|
| `azure-2023` | Llama2-70B, BLOOM-176B | A100, H100 |
| `azure-2025` | language parts of Llama3.2-11B and InternVL-2.5 26B | A100 |
| `ghcp-2026` | Qwen3-32B; Qwen3-235B-A22B | A100; A100, H200 |
| `mooncake` | LLaMA3-70B | A800 |
| `qwen-bailian` | Qwen2-7B, Llama2-13B, Llama3-70B | A800 |
| `servegen/conversations` | Qwen2.5-14B; Qwen2.5-72B | A100; H20 |
| `servegen/offline-d`, `-e`, `-f` | Qwen3-30B-A3B; Qwen3-32B | H20; H20, H100 |
| `swissai` | the model of each request | GH200, A100 |

[report.md](kavier_results/paper_setups/report.md) and `summary.csv` have one row per run, with the section of the paper. The times of every
request are in `requests/<trace>/<model>_<gpu>.parquet` (280 MB, not in git); join them with `parsed_data/` on `request_index`. Running only
some traces keeps the results of the others. The limits of Kavier are in the report: above all, it simulates one request at a time on one GPU,
while the papers use up to 8 GPUs per model.

## Splitwise scenario (`kavier_results/splitwise/`)

Which GPU for the prefill and which for the decode, if we serve the Splitwise traces (`azure-2023`) with Llama 2 70B on A100 and H100?

```
git submodule update --init                     # once: Kavier is in external/kavier
cd kavier_scripts
python3 splitwise_scenario.py                   # ~1 second
python3 splitwise_latex.py                      # optional: the charts as LaTeX figures, from the CSV files
```

It simulates every request on both GPUs with Kavier, compares time, energy and cost of each phase and of the four ways to combine the
GPUs, and repeats the choice with the speeds measured in the Splitwise paper. See [report.md](kavier_results/splitwise/report.md). Kavier
has no batching or queueing and does not check if the model fits into the memory, so compare the GPUs and do not use the latencies as
predictions.

`splitwise_latex.py` writes the three charts as compact pgfplots figures with their captions to `kavier_results/splitwise/latex/`
(`gpu_per_phase.tex`, `kavier_vs_measured.tex`, `configurations.tex`; all three in `preview.pdf`). Each file is a whole `figure` that
fits `\linewidth`, also one column of a paper with two. In the document: `\usepackage{pgfplots}`, `\usepgfplotslibrary{groupplots}`,
`\pgfplotsset{compat=1.18}` and `\input{gpu_per_phase.tex}`.

## Analysis (`analysis_results/`)

```
cd analysis_scripts
python3 run_all.py                              # ~80 seconds, 5 GB of memory; or only some topics: python3 run_all.py latency kv_cache
```

[analysis_results/README.md](analysis_results/README.md) has one table with the main numbers of every trace. Each topic has a folder with
`report.md` (tables and charts), the tables as CSV and the charts as PNG:

| Topic | Question | Traces |
|---|---|---|
| `token_share` | How many of the tokens are input, how many output? | all |
| `medians` | Medians of tokens, latency, time between arrivals, requests per session, ... | all |
| `latency` | Is a long latency due to the input or the output tokens? | Copilot, ServeGen offline-d/e/f, Swiss AI |
| `kv_cache` | How many prompt tokens does a prefix cache save with LRU, LFU, FIFO, the optimal policy or a time to live? | Mooncake, Qwen, Swiss AI bucket sample (simulated); Copilot (observed) |
| `failures` | How many requests fail, when, and for which models? | Copilot, Swiss AI |

- Traces whose parquet file is missing are skipped, and a new run replaces the old results. Build the Copilot and Swiss AI files first, or
  their results disappear.
- `latency` shows what the latency goes along with. No trace measures prefill, decode and queueing separately.
- `kv_cache` simulates one cache for the whole trace, block by block. Kavier's cache works differently (see above), so its hit ratios differ.

## Add a source

Write `download_scripts/download_<source>.py` (a list of `File`s) and `parser_scripts/parse_<source>.py`: it passes the columns the
source has to `common.write_trace()`, which applies the rules above, checks the values and writes the parquet file and its metadata.
