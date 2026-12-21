# LLM Trace Archive

Public traces of LLM workloads, collected from different sources and converted to one format per workload type:

- **Inference:** 7 sources, 17 traces, 27.1 M requests. One row per LLM request.
- **Fine-tuning:** 3 sources, 9 traces, 70,210 jobs. One row per fine-tuning job.

For every trace the archive keeps where it comes from (paper, venue, licence), what was dropped while parsing and why, and the known
issues to watch for. It also includes an analysis of the traces, simulations of the traces with the
[Kavier](https://atlarge-research.github.io/Kavier/) simulator, and a static website for browsing them, modelled on the Workflow
Trace Archive.

## Repository layout

```
traces/
  inference/        download, parse, analyse and simulate the inference traces (see its README)
  fine-tuning/      download, parse and normalise the fine-tuning traces, and characterise them (see its README)
  read_parquet.py   print the first rows of any parquet file of the archive
website/            the site generator: Python + Jinja2 templates (see its README)
docs/               the built site, served by GitHub Pages
external/kavier/    our fork of Kavier, as a git submodule
kavier_output/      single Kavier runs used as examples on the site
```

## Traces

### Inference

| Source | Traces | Paper venue | Licence |
|---|---|---|---|
| Azure LLM Inference Trace 2023 | `code`, `conv` | ISCA 2024 (Splitwise) | CC-BY-4.0 |
| Azure LMM Inference Trace 2025 | `multimodal` | SoCC 2025 | CC-BY-4.0 |
| GitHub Copilot Coding Agent Traces 2026 | `coding-agent` | arXiv preprint 2026 | CC-BY-4.0 |
| Mooncake (Moonshot AI, Kimi) | `conversation`, `toolagent`, `synthetic` | FAST 2025 | Apache-2.0 |
| Qwen-Bailian (Alibaba Cloud) | `to-c`, `to-b`, `thinking`, `coder` | USENIX ATC 2025 | Apache-2.0 |
| ServeGen (Alibaba Cloud Model Studio) | `conversations`, `offline-d`, `-e`, `-f` | NSDI 2026; SOSP 2026 | Apache-2.0 |
| Swiss AI / DataSys (ETH Zurich) | `all`, `qwen3-32b-buckets-sample` | OSDI 2026 | unclear: do not redistribute |

All inference traces share 21 columns in seven groups: core (arrival time, input and output tokens), outcome (latency, status), prefix
cache, content, sessions, agents, and model and GPU. A value the source does not have is null, never made up. Metadata about sources,
traces, models and GPUs is in `traces/inference/parsed_data/metadata/`. See [traces/inference/README.md](traces/inference/README.md).

### Fine-tuning

| Source | Traces | Paper venue | Licence |
|---|---|---|---|
| AcmeTrace (Shanghai AI Lab) | `kalos`, `seren` (SFT jobs only) | NSDI 2024 | CC-BY-4.0 |
| MLPerf Training, Llama 2 70B LoRA | rounds v4.0 to v6.1 | MLSys 2020 | Apache-2.0 (v4.1: none stated) |
| LLM-PowerTrace | `power_trace` | preprint | CC-BY-4.0 |

Every job has the same nested schema: the required fields `source`, `trace`, `job_id`, `is_valid` and a `workload` group whose field
names match Kavier's training input, plus optional `training`, `scheduling`, `execution`, `energy` and `benchmark` groups. See
[traces/fine-tuning/README.md](traces/fine-tuning/README.md).

## Quick start

The parsed traces are in git as parquet files, so you can read them without running anything:

```
pip install pandas pyarrow
python3 traces/read_parquet.py traces/inference/parsed_data/azure-2023/code.parquet -n 5
python3 traces/read_parquet.py traces/fine-tuning/data/unified/power_trace/power_trace.parquet
```

```python
import pandas as pd
df = pd.read_parquet("traces/inference/parsed_data/qwen-bailian/to-c.parquet")
```

Two inference traces are **not** in git and must be built with the scripts: `ghcp-2026` (208 MB, over GitHub's 100 MB limit) and
`swissai` (licence unclear, so neither raw nor parsed files are redistributed).

## Rebuilding everything

Tested with Python 3.12. Each part has its own `requirements.txt`.

**Inference**: download (~11 GB, resumable, every file checked against a pinned sha256), then parse (~2 minutes):

```
cd traces/inference
pip install -r requirements.txt
python3 download_scripts/download_all.py
python3 parser_scripts/parse_all.py
python3 parser_scripts/fetch_model_specs.py
python3 analysis_scripts/run_all.py              # tables and charts in analysis_results/
```

**Fine-tuning**: download (needs `wget` and `git`), parse, normalise, convert to parquet:

```
cd traces/fine-tuning
pip install -r requirements.txt pyarrow
(cd data && bash download_raw_data.sh)
python3 parser/parse_acme.py && python3 parser/parse_mlperf.py && python3 parser/parse_power_trace.py
python3 normalize.py
python3 parquet/parquet.py
python3 characterize.py                          # numbers and figures of the fine-tuning README
```

**Kavier simulations**: need the submodule:

```
git submodule update --init
cd traces/inference/kavier_scripts
python3 to_kavier.py                             # traces in Kavier's input format
python3 run_paper_setups.py                      # every trace with the models and GPUs of its paper
python3 splitwise_scenario.py                    # A100 vs H100 for prefill and decode, on the Azure 2023 traces
```

**Website**: rebuild `docs/` after changing the data or the templates:

```
pip install -r website/requirements.txt
python3 website/build.py
python3 -m http.server 8000 -d docs              # open http://localhost:8000
```

The subfolder READMEs explain every step and their options.

## Results

- **Inference analysis**: [traces/inference/analysis_results/](traces/inference/analysis_results/README.md). Covers token shares,
  medians, what latency depends on, prefix-cache hit rates under different eviction policies, and failures.
- **Fine-tuning characterisation**: [traces/fine-tuning/README.md](traces/fine-tuning/README.md#characterization). Covers power draw
  by GPU and method, ACME failures and arrival cycles, and MLPerf software vs hardware speedups.
- **Kavier**: [paper setups](traces/inference/kavier_results/paper_setups/report.md) and the
  [Splitwise scenario](traces/inference/kavier_results/splitwise/report.md).

Kavier simulates one request at a time on one GPU, with no batching, queueing or memory check. Use its results to compare
configurations, not as latency predictions.

## Contributors

<a href="https://github.com/sidsbgithub/LLM-Trace-Archive/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=sidsbgithub/LLM-Trace-Archive" />
</a>

* [Siddhant Singh Bisht](https://github.com)
* [Daniele Marchetilli](https://github.com)
* [Arish Rahil Shah](https://github.com)
