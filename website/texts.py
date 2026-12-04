"""Hand-written content of the site: column documentation, domains, workflows, about page.

Numbers are not written here: build.py computes them from the data files, so the text cannot go stale.
"""

REPO = "https://github.com/sidsbgithub/LLM-Trace-Archive"
BLOB = REPO + "/blob/main/"
TREE = REPO + "/tree/main/"
KAVIER_FORK = "https://github.com/sidsbgithub/Kavier"
KAVIER_BRANCH = "add-qwen3-32b"
KAVIER_UPSTREAM = "https://github.com/atlarge-research/Kavier"

# Domain of each inference trace (agreed with the team). Empty traces have none.
DOMAINS = {
    "azure-2023/code": "coding",
    "qwen-bailian/coder": "coding",
    "azure-2023/conv": "chat",
    "mooncake/conversation": "chat",
    "mooncake/synthetic": "chat",
    "qwen-bailian/to-c": "chat",
    "qwen-bailian/thinking": "chat",
    "servegen/conversations": "chat",
    "swissai/all": "chat",
    "swissai/qwen3-32b-buckets-sample": "chat",
    "ghcp-2026/coding-agent": "agent",
    "mooncake/toolagent": "agent",
    "qwen-bailian/to-b": "agent",
    "azure-2025/multimodal": "multimodal",
    "servegen/offline-d": "batch",
    "servegen/offline-e": "batch",
    "servegen/offline-f": "batch",
}
DOMAIN_ORDER = ["chat", "coding", "agent", "multimodal", "batch"]

# The 21 columns, in six groups. (name, unit, what null means, description)
COLUMN_GROUPS = [
    ("identity", "Identity", "Which trace a row belongs to and where it stands in it.", [
        ("trace_id", "", "never null",
         "Key of the trace in traces.json, written as <source>/<trace>."),
        ("request_index", "", "never null",
         "Position of the request, 0 to n-1, in arrival order. Batch jobs without arrival times keep the order in which "
         "the requests were submitted."),
    ]),
    ("time", "Time", "When a request arrived and how long it took.", [
        ("arrival_s", "seconds", "the source has no arrival times (batch jobs)",
         "Seconds since the start of the trace. The wall-clock start is start_time_utc in traces.json, where the source "
         "gives one."),
        ("latency_s", "seconds", "the source does not log latency, or logs a negative duration",
         "End-to-end time of the request. Completion time is arrival_s + latency_s."),
    ]),
    ("size", "Size", "How big a request is and what it contains.", [
        ("num_input_tokens", "tokens", "no count in the source; the row is kept only because it has a status",
         "Tokens in the whole prompt, conversation history included."),
        ("num_output_tokens", "tokens", "no count in the source; the row is kept only because it has a status",
         "Tokens the model generated."),
        ("num_cached_tokens", "tokens", "the provider's prefix cache is not logged",
         "Input tokens that the provider served from its prefix cache. Observed, not simulated."),
        ("image_count", "images", "the trace has no image counts", "Images in the request."),
        ("max_tokens", "tokens", "the client's limit is not logged", "Output limit set by the client."),
        ("hashed_input", "hash IDs", "the source has no hashes",
         "Hash IDs of consecutive token blocks of the prompt. Equal IDs mean equal blocks, so they show shared "
         "prefixes. The block size is tokens_per_hash_block in traces.json."),
        ("hashed_output", "hash IDs", "the source has no hashes", "The same for the generated tokens."),
        ("input_text", "text", "no trace has prompt text so far", "Prompt text."),
        ("input_type", "label", "the source does not log a type",
         "Request type as the source logged it (text, image, api, coder, ...)."),
    ]),
    ("sessions", "Sessions and agents", "How requests belong together: conversations, turns and agent calls.", [
        ("session_id", "ID", "the source has no sessions",
         "Conversation the request belongs to. Integer IDs of the source are kept; hashed or missing IDs are "
         "replaced by positions."),
        ("turn_id", "position", "the source has no sessions",
         "Turn within the session, from 0 (Qwen's raw turn starts at 1 and is shifted)."),
        ("parent_request_index", "row", "the source does not link turns, or the turn has no parent",
         "request_index of the previous turn, where the source links the turns."),
        ("call_id", "position", "not an agent trace", "LLM call within one turn of an agent, from 0."),
        ("initiator", "label", "the source does not say who caused the call", "Who caused the call: user or agent."),
    ]),
    ("outcome", "Outcome", "Whether a request succeeded.", [
        ("status", "label", "the source has no status",
         "ok, error, cancelled or unknown. The raw values behind each one are in status_mapping in traces.json."),
    ]),
    ("hardware", "Model and hardware", "What served the request.", [
        ("model_id", "key", "one model for the whole trace (then it is in traces.json), or unknown",
         "Key in models.json."),
        ("gpu_id", "key", "one GPU for the whole trace (then it is in traces.json), or unknown", "Key in gpus.json."),
    ]),
]
COLUMNS = [c[0] for g in COLUMN_GROUPS for c in g[3]]

# Fields of the trace entries in traces.json: (field, type, description)
TRACE_FIELDS = [
    ("trace_id", "text", "<source>/<trace>, the same value as the trace_id column."),
    ("source_id", "text", "Key in sources.json."),
    ("name", "text", "Trace name within the source."),
    ("file", "text or null", "Path of the parquet file, relative to parsed_data/. Null if every row was dropped."),
    ("gpu_id, model_id", "text or null", "Set when every request of the trace used the same GPU or model."),
    ("start_time_utc", "ISO 8601 or null", "Wall-clock time of arrival_s = 0."),
    ("description", "text", "What the trace is, and what the paper used for its own experiments."),
    ("known_issues", "list of text", "Pitfalls to read before using the trace."),
    ("rows_read, row_count", "int", "Rows in the raw files; rows written to the parquet file."),
    ("rows_dropped", "{reason: count}", "Why rows were dropped, and how many."),
    ("status_mapping", "{raw: status} or null", "How the raw status values map to ok, error, cancelled and unknown."),
    ("error_rates", "{status: share} or null", "Share of rows with error, cancelled and unknown."),
    ("tokens_per_hash_block", "int or null", "Tokens per hash ID in hashed_input and hashed_output."),
    ("percentiles", "{column: {mean, min, p1, ..., p99, max}}", "Distribution of each numeric column that has data."),
    ("column_fill", "{column: share}", "Share of rows in which each of the 21 columns is not null."),
]

# Rules every parser follows (README of traces/inference).
RULES = [
    ("A value the source does not have is null.", "Nothing is estimated or filled in."),
    ("Rows without token counts are kept only if they have a status.",
     "They exist in ghcp-2026/coding-agent and swissai/all. Simulators need both counts, so filter them out first."),
    ("IDs are integers.", "Integer IDs of the source are kept; hashed IDs (Copilot) and missing ones (ServeGen "
     "conversations) are replaced by positions. turn_id starts at 0 everywhere."),
    ("Model and GPU are only filled if the source states them.",
     "What a paper used for its own experiments is in the trace description."),
]

# Workflow on the format page. Paths are relative to the repository root.
INF = "traces/inference/"
WORKFLOW = [
    {"title": "Download", "folder": INF + "download_scripts", "scripts": [
        "download_all.py", "download_azure_2023.py", "download_azure_2025.py", "download_ghcp_2026.py",
        "download_mooncake.py", "download_qwen_bailian.py", "download_servegen.py", "download_swissai.py", "common.py"],
     "output": "raw_data/", "output_link": None,
     "text": "Fetches the original files and checks each against a pinned sha256."},
    {"title": "Parse", "folder": INF + "parser_scripts", "scripts": [
        "parse_all.py", "parse_azure_2023.py", "parse_azure_2025.py", "parse_ghcp_2026.py", "parse_mooncake.py",
        "parse_qwen_bailian.py", "parse_servegen.py", "parse_swissai.py", "fetch_model_specs.py", "common.py"],
     "output": "parsed_data/ + metadata/", "output_link": TREE + INF + "parsed_data",
     "text": "Writes one parquet file per trace in the unified format, and its entry in the metadata files."},
    {"title": "Convert", "folder": INF + "kavier_scripts", "scripts": ["to_kavier.py"],
     "output": "kavier_data/", "output_link": None,
     "text": "Keeps the columns that Kavier reads and the requests that have both token counts."},
    {"title": "Simulate", "folder": INF + "kavier_scripts", "scripts": ["splitwise_scenario.py"],
     "extra": [("kavier inference", KAVIER_FORK + "/blob/" + KAVIER_BRANCH + "/src/kavier/cli/inference.py")],
     "output": "kavier_results/", "output_link": TREE + INF + "kavier_results",
     "text": "Runs kavier inference from our fork of Kavier on the converted traces."},
]
ANALYSIS_STEP = {"title": "Analyse", "folder": INF + "analysis_scripts", "scripts": [
    "run_all.py", "token_share.py", "medians.py", "latency.py", "kv_cache.py", "failures.py", "common.py"],
    "output": "analysis_results/", "output_link": TREE + INF + "analysis_results",
    "text": "Reads parsed_data/ and writes the tables and charts shown on each trace page."}

PEOPLE = ["Siddhant", "Daniele Marchetilli", "Arish Rahil Shah"]  # authors in the git history (footer)

# Candidates we looked at and left out (from the selection notes of the project).
REJECTED = [
    ("WildChat-4.8M", "The only candidate with real text. It needs a tokenizer, is 15 GB, has no failures, and times "
                      "its latency only to the second."),
    ("TraceLab (UW)", "The same kind of workload as Copilot, but from 43 users instead of production scale."),
    ("LMCache agentic traces", "Generated by benchmark runs, not real traffic."),
    ("Swiss AI data.jsonl", "An older export of the same requests as the Swiss AI trace."),
]

# Fine-tuning workflow (traces/fine-tuning/README.md and the docstrings of its scripts).
FT = "traces/fine-tuning/"
FT_WORKFLOW = [
    {"title": "Download", "folder": FT + "data", "scripts": ["download_raw_data.sh"],
     "output": "data/raw/", "output_link": None,
     "text": "Fetches the AcmeTrace job traces at a pinned commit, the MLPerf Training result repositories and the "
             "power-trace bundles."},
    {"title": "Parse", "folder": FT + "parser", "scripts": ["parse_acme.py", "parse_mlperf.py", "parse_power_trace.py"],
     "output": "data/parsed/", "output_link": TREE + FT + "data/parsed",
     "text": "One CSV per trace, one row per job: the SFT jobs of AcmeTrace, one row per MLPerf run log, one row per "
             "power-trace run."},
    {"title": "Normalize", "folder": FT, "scripts": ["normalize.py"],
     "output": "data/normalized/", "output_link": TREE + FT + "data/normalized",
     "text": "Renames the columns to the field names of Kavier's training input, maps model and GPU names to "
             "Kavier's, and sets is_valid."},
    {"title": "Convert", "folder": FT + "parquet", "scripts": ["parquet.py", "schema.py"],
     "output": "data/unified/", "output_link": TREE + FT + "data/unified",
     "text": "Writes one parquet file per trace with the nested schema of schema.py."},
    {"title": "Simulate", "folder": FT, "scripts": [],
     "extra": [("kavier training", KAVIER_FORK + "/blob/" + KAVIER_BRANCH + "/src/kavier/cli/training.py")],
     "output": "throughput per job", "output_link": "",
     "text": "Runs kavier training from our fork of Kavier with the seven workload fields of a job."},
]
FT_ANALYSIS_STEP = {"title": "Characterize", "folder": FT, "scripts": ["characterize.py"],
                    "output": "figures/ and README.md", "output_link": TREE + FT + "figures",
                    "text": "Reads data/normalized/ and writes the statistics and figures of the fine-tuning README."}
# How normalize.py fills the fields of the fine-tuning worked example (a power-trace run).
FT_EXAMPLE_RULES = {
    "source": "the folder of the file",
    "trace": "the name of the file",
    "job_id": "run_id",
    "is_valid": "true: the run has a run time and is not shorter than 20 minutes at idle power (below 115 W per GPU)",
    "workload.model_name": "model, mapped to Kavier's name (meta-llama/Llama-2-13b-chat-hf is Llama-2-13B)",
    "workload.method": "method, in lower case",
    "workload.gpu_model": "gpu_type, mapped to Kavier's name (H200 is H200 SXM)",
    "workload.tokens_per_sample": "sequence_length",
    "workload.batch_size": "microbatch_size",
    "workload.number_gpus": "gpu_count",
    "workload.number_nodes": "1: every power-trace run uses one node",
    "execution.train_runtime": "duration_observed_s",
    "energy.energy_wh": "total_energy_wh",
    "energy.gpu_power_watts": "mean_power_per_gpu_w",
}

# Fine-tuning sources (traces/fine-tuning/README.md).
FT_SOURCES = {
    "acme_trace": {
        "name": "AcmeTrace", "paper": "Characterization of Large Language Model Development in the Datacenter",
        "venue": "NSDI '24", "year": 2024, "link": "https://arxiv.org/abs/2403.07648",
        "repository": "https://github.com/InternLM/AcmeTrace", "home": "https://github.com/InternLM/AcmeTrace",
        "license": "CC-BY-4.0", "parser": "parse_acme.py",
        "description": "Supervised fine-tuning (SFT) jobs from the job trace of the {cluster} cluster, one row per job. "
                       "The parser keeps the rows with type SFT.",
    },
    "mlperf": {
        "name": "MLPerf Training", "paper": "MLPerf Training Benchmark", "venue": "MLSys 2020", "year": 2020,
        "link": "https://arxiv.org/abs/1910.01500", "repository": "https://github.com/mlcommons/training_results_v{version}",
        "home": "https://github.com/mlcommons",
        "license": "Apache-2.0", "parser": "parse_mlperf.py",
        "description": "Llama 2 70B LoRA runs from the result logs of MLPerf Training {version}, one row per run log.",
    },
    "power_trace": {
        "name": "LLM power trace",
        "paper": "LLM-PowerTrace: A Dataset of Time-Resolved GPU Power Traces for AI Compute",
        "venue": "preprint, under submission", "year": 2026, "link": "https://arxiv.org/abs/2610.38315",
        "repository": "https://github.com/systems-power-review/AI-power-trace-explorer",
        "home": "https://github.com/systems-power-review/AI-power-trace-explorer",
        "license": "CC-BY-4.0 (data), Apache-2.0 (code)", "parser": "parse_power_trace.py",
        "description": "Fine-tuning runs with time-resolved GPU power, one row per run: full fine-tuning, LoRA and QLoRA "
                       "on one node with four GPUs.",
    },
}
FT_LICENSE_EXCEPTIONS = {"mlperf_v4.1_llama2_70b_lora": "none stated in the repository"}

# Fine-tuning field documentation: group -> (intro, {field: description}); types come from the parquet schema.
FT_GROUPS = [
    ("job", "Job", "required", "Which trace a job belongs to, and whether it counts.", {
        "source": "Source of the job: acme_trace, mlperf or power_trace.",
        "trace": "Trace within the source.",
        "job_id": "ID of the job, unique within the trace.",
        "is_valid": "True if the job has a run time and, where the trace has a state, completed. Power-trace runs "
                    "shorter than 20 minutes at idle power (below 115 W per GPU) are not valid.",
    }),
    ("workload", "Workload", "required", "What was trained, with Kavier's training-input field names.", {
        "model_name": "Model that was fine-tuned.",
        "method": "Fine-tuning method (full, lora or qlora in these traces).",
        "gpu_model": "GPU type.",
        "tokens_per_sample": "Sequence length of one sample.",
        "batch_size": "Samples per GPU per step.",
        "number_gpus": "GPUs per node.",
        "number_nodes": "Nodes.",
        "total_gpus": "GPUs in total.",
    }),
    ("training", "Training", "optional", "How the training was set up.", {
        "workload_type": "Kind of workload as the source names it.",
        "global_batch_size": "Samples per step over all GPUs.",
        "grad_accum_steps": "Gradient accumulation steps.",
        "parallelism": "Parallelism as the source writes it (for example DP=1, TP=4, PP=1).",
        "precision": "Training precision.",
        "compute_dtype": "Data type of the computation.",
        "quantization_bits": "Bits of the quantized weights (4 for QLoRA runs that record it).",
        "model_family": "Model family.",
        "checkpoint_interval": "Interval between checkpoints.",
    }),
    ("scheduling", "Scheduling", "optional", "How the cluster scheduler saw the job.", {
        "user": "User who submitted the job, as an ID of the source.",
        "type": "Job type in the scheduler.",
        "cpu_num": "CPUs requested.",
        "mem_per_pod_GB": "Memory per pod in GB.",
        "shared_mem_per_pod": "Shared memory per pod.",
        "submit_time": "Submission time (UTC).",
        "queue_time": "Seconds between submission and start.",
    }),
    ("execution", "Execution", "optional", "How the job ran.", {
        "run_id": "ID of the run.",
        "state": "Final state of the job.",
        "start_time": "Start time (UTC).",
        "end_time": "End time (UTC).",
        "fail_time": "Time of the failure (UTC).",
        "stop_time": "Time the job was stopped (UTC).",
        "train_runtime": "Run time in seconds.",
        "init_time_s": "Initialization time in seconds.",
        "gpu_time": "GPU time in GPU-seconds.",
        "duration_declared_min": "Duration the source declares, in minutes.",
    }),
    ("energy", "Energy", "optional", "Power and energy of the run.", {
        "gpu_power_watts": "Mean power per GPU in watts.",
        "energy_wh": "Energy of the run in watt-hours.",
        "mean_total_power_w": "Mean total power of all GPUs in watts.",
        "p95_total_power_w": "95th percentile of the total power.",
        "p99_total_power_w": "99th percentile of the total power.",
        "max_total_power_w": "Maximum total power.",
        "ramp_up_p95_1s_w_per_s": "95th percentile of the power increase within one second.",
        "ramp_up_p99_1s_w_per_s": "99th percentile of the power increase within one second.",
        "ramp_down_p99_1s_w_per_s": "99th percentile of the power decrease within one second.",
        "ramp_event_frequency_1s": "Frequency of power ramps within one second.",
        "num_samples": "Power samples in the run.",
        "num_gpus_observed": "GPUs with power samples.",
        "sampling_interval_declared_s": "Sampling interval the source declares.",
        "sampling_interval_observed_median_s": "Median observed sampling interval.",
        "sampling_interval_observed_p95_s": "95th percentile of the observed sampling interval.",
    }),
    ("benchmark", "Benchmark", "optional", "MLPerf submission details.", {
        "company": "Submitting organization.",
        "system_name": "Name of the submitted system.",
        "log_file": "Result log the row was parsed from.",
        "final_eval_accuracy": "Accuracy at the last evaluation.",
        "num_evals": "Evaluations during the run.",
        "samples_count_at_stop": "Samples processed when the run stopped.",
    }),
]
KAVIER_TRAINING_FIELDS = ["model_name", "method", "gpu_model", "tokens_per_sample", "batch_size", "number_gpus",
                          "number_nodes"]
