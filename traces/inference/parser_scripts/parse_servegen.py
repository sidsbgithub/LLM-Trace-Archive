#!/usr/bin/env python3
"""Parse ServeGen (Alibaba Cloud Model Studio): conversations (one JSON file) and offline-a to offline-f (one JSONL file each)."""
import numpy as np
import orjson

from common import main, raw_file, read_jsonl, utc, write_trace

SOURCE = {
    "source_id": "servegen", "name": "ServeGen (Alibaba Cloud Model Studio)",
    "paper": "ServeGen: Workload Characterization and Generation of Large Language Model Serving in Production "
             "(conversations); Batched in Back: Characterizing and Optimizing Offline LLM Inference in Production with ACDC "
             "(offline)",
    "venue": "NSDI 2026 (conversations); SOSP 2026 (offline)",
    "link": "https://arxiv.org/abs/2505.09999 (conversations); https://doi.org/10.1145/3830418.3843877 (offline)",
    "repository": "https://github.com/alibaba/ServeGen",
    "license": "Apache-2.0",
}
WORKLOADS = {  # offline/README.md
    "a": "dictionary translation", "b": "text generation", "c": "image captioning",
    "d": "generation-heavy (short input, long output)", "e": "scoring and classification (long input, short output)",
    "f": "multimodal, balanced input and output",
}


def parse_conversations(trace):
    conversations = orjson.loads(raw_file("servegen", "conversations_hashed.json").read_bytes())
    turns = [(c, i, t) for c, conv in enumerate(conversations) for i, t in enumerate(conv)]
    ms = np.array([round(t["timestamp"] * 1000) for _, _, t in turns])  # raw: Unix seconds with millisecond precision
    write_trace("servegen", trace, {
        "num_input_tokens": [t["input_token_count"] for _, _, t in turns],
        "num_output_tokens": [t["output_token_count"] for _, _, t in turns],
        "arrival_s": (ms - ms.min()) / 1000,
        "session_id": [c for c, _, _ in turns],
        "turn_id": [i for _, i, _ in turns],
        "hashed_input": [t["input_tokens"] for _, _, t in turns],
        "hashed_output": [t["output_tokens"] for _, _, t in turns],
    }, rows_read=len(turns), start_time_utc=utc(np.datetime64(int(ms.min()), "ms")), tokens_per_hash_block=1,
        description="Multi-turn conversations over about 24 hours. Model and GPU are not disclosed.",
        known_issues=[
            "hashed_input has one hash per token, but only for part of the prompt (it looks like the new user message): it is "
            "always shorter than num_input_tokens, so the full prompt cannot be rebuilt and prefix caching cannot be simulated "
            "from it. hashed_output covers the whole output.",
            "The release is a selection: every conversation has at least 2 turns, so single-turn traffic is missing.",
            "The source has no IDs: session_id is the position of the conversation in the raw file, turn_id the position of the "
            "turn in the conversation.",
        ])


def parse_offline(trace):
    letter = trace[-1]
    recs, read, dropped = read_jsonl(raw_file("servegen", f"trace_{letter}.jsonl"), ["request_id", "type", "input_length"])
    recs.sort(key=lambda r: r["request_id"])
    columns = {"num_input_tokens": [r["input_length"] for r in recs], "input_type": [r["type"] for r in recs],
               "num_output_tokens": np.array([r.get("output_length") for r in recs], dtype=float)}
    issues = ["Batch job: the requests are submitted together, so there is no arrival time. request_index is the order in the "
              "submitted file."]
    if "duration" in recs[0]:
        columns["latency_s"] = [r["duration"] / 1000 for r in recs]  # raw: milliseconds
        if recs[0]["type"] == "multimodal":
            issues.append("The requests contain images, but the source does not say how many.")
    else:
        issues.append("Left out of the archive: the source has no output lengths and no status for this job, only input lengths, "
                      "block hashes and image IDs.")
    write_trace("servegen", trace, columns, rows_read=read, dropped=dropped, known_issues=issues,
                description=f"One offline batch job: {WORKLOADS[letter]}. Model and GPU are not disclosed.")


if __name__ == "__main__":
    main(SOURCE, {"conversations": parse_conversations, **{f"offline-{x}": parse_offline for x in WORKLOADS}}, __doc__)
