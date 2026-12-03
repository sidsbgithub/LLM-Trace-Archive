# Inference traces

LLM inference traces from 7 sources, converted to one format: one parquet file per trace, one row per LLM request.

```
download_scripts/  one script per source + common.py; they fill raw_data/
raw_data/          original files, not in git
parser_scripts/    one parser per source + common.py (schema, row rule, writer, metadata)
parsed_data/       <source>/<trace>.parquet and metadata/*.json
```

## Run

```
pip install -r requirements.txt                 # only for the parsers; tested with Python 3.12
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

## Add a source

Write `download_scripts/download_<source>.py` (a list of `File`s) and `parser_scripts/parse_<source>.py`: it passes the columns the
source has to `common.write_trace()`, which applies the rules above, checks the values and writes the parquet file and its metadata.
