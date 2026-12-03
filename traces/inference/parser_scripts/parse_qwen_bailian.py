#!/usr/bin/env python3
"""Parse Qwen Bailian (Alibaba Cloud): to-c, to-b, thinking and coder, one JSONL file each."""
import numpy as np
import pyarrow as pa

from common import main, raw_file, read_jsonl, write_trace

SOURCE = {
    "source_id": "qwen-bailian", "name": "Qwen-Bailian usage traces (Alibaba Cloud)",
    "paper": "KVCache Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider",
    "venue": "USENIX ATC 2025", "link": "https://www.usenix.org/conference/atc25/presentation/wang-jiahao",
    "repository": "https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon",
    "license": "Apache-2.0",
}
FILES = {"to-c": "qwen_traceA", "to-b": "qwen_traceB", "thinking": "qwen_thinking", "coder": "qwen_coder"}
SETUP = (" Two-hour sample from a serving cluster with a Qwen model; the exact model and the GPU are not disclosed (the paper's "
         "own experiments use Qwen2-7B, Llama2-13B and Llama3-70B on A800 GPUs).")
DESCRIPTION = {
    "to-c": "Chat-style interactive services for consumers (trace A in the paper)." + SETUP,
    "to-b": "API-driven task automation for businesses (trace B in the paper)." + SETUP,
    "thinking": "Reasoning-intensive chat with long outputs; released with the repository, not described in the paper." + SETUP,
    "coder": "Code generation; released with the repository, not described in the paper." + SETUP,
}
CONTENT = ("hashed_input: 16-token blocks, the last one may be partial. An ID depends only on the tokens of its own block, so a "
           "cached prefix is only shared while all IDs from the start are equal. IDs are only comparable within one trace.")
PREFIX = ("hashed_input: 16-token blocks, the last one may be partial. An ID also depends on all earlier blocks, so equal IDs mean "
          "an equal prefix. IDs are only comparable within one trace.")
SESSIONS = ("session_id is not in the raw data: it is the request_index of the first turn, found by following the parent links. "
            "turn_id starts at 0 (raw turn - 1).")
ISSUES = {"to-c": [CONTENT, SESSIONS], "thinking": [PREFIX, SESSIONS], "coder": [PREFIX, SESSIONS],
          "to-b": [CONTENT, SESSIONS, "No request has a parent: every request is its own session with one turn."]}
FIELDS = ["chat_id", "parent_chat_id", "timestamp", "input_length", "output_length", "type", "turn", "hash_ids"]


def parse(trace):
    recs, read, dropped = read_jsonl(raw_file("qwen-bailian", f"{FILES[trace]}_blksz_16.jsonl"), FIELDS)
    row_of = {r["chat_id"]: i for i, r in enumerate(recs)}
    parent = np.array([row_of.get(r["parent_chat_id"], -1) for r in recs])
    session = np.arange(len(recs))
    for i, p in enumerate(parent):  # parents come before their children in the file
        if p >= 0:
            session[i] = session[p]
    if any(r["chat_id"] != i for i, r in enumerate(recs)) or any(a["timestamp"] > b["timestamp"] for a, b in zip(recs, recs[1:])):
        raise ValueError(f"{trace}: chat_id is not the arrival order, so it cannot be used as request_index")
    write_trace("qwen-bailian", trace, {
        "num_input_tokens": [r["input_length"] for r in recs],
        "num_output_tokens": [r["output_length"] for r in recs],
        "arrival_s": [r["timestamp"] for r in recs],
        "session_id": session,
        "turn_id": [r["turn"] - 1 for r in recs],
        "parent_request_index": pa.array(parent, mask=parent < 0),
        "hashed_input": [r["hash_ids"] for r in recs],
        "input_type": [r["type"] for r in recs],
    }, rows_read=read, dropped=dropped, description=DESCRIPTION[trace], known_issues=ISSUES[trace], tokens_per_hash_block=16)


if __name__ == "__main__":
    main(SOURCE, {t: parse for t in FILES}, __doc__)
