#!/usr/bin/env python3
"""Parse Mooncake (FAST'25): conversation, toolagent and synthetic, one JSONL file each."""
from common import main, raw_file, read_jsonl, write_trace

SOURCE = {
    "source_id": "mooncake", "name": "Mooncake FAST'25 traces (Moonshot AI, Kimi)",
    "paper": "Mooncake: Trading More Storage for Less Computation - A KVCache-centric Architecture for Serving LLM Chatbot",
    "venue": "FAST 2025", "link": "https://www.usenix.org/conference/fast25/presentation/qin",
    "repository": "https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release",
    "license": "Apache-2.0",
}
SETUP = (" Model and GPU are not disclosed; the paper's own experiments use a dummy model with the LLaMA3-70B architecture "
         "on nodes with 8 A800 GPUs.")
DESCRIPTION = {
    "conversation": "Sample of one hour of online chat requests." + SETUP,
    "toolagent": "Sample of one hour of online tool and agent requests." + SETUP,
    "synthetic": "Built from public datasets with Poisson arrivals, keeping the order within multi-turn conversations; "
                 "not production traffic." + SETUP,
}
HASHES = ("hashed_input: 512-token blocks, the last one may be partial. An ID also depends on all earlier blocks, so equal IDs "
          "mean an equal prefix. IDs are only comparable within one trace.")
TICKS = "Arrival times are logged in steps of about 3 s (about 10 to 20 requests each), so short-term burstiness is not real."
OVERLAP = ("10,938 of the 12,031 requests in conversation are also in toolagent (same arrival time and token counts): do not "
           "merge the two traces or treat them as independent.")
ISSUES = {"conversation": [HASHES, TICKS, OVERLAP], "toolagent": [HASHES, TICKS, OVERLAP], "synthetic": [HASHES]}


def parse(trace):
    recs, read, dropped = read_jsonl(raw_file("mooncake", f"{trace}_trace.jsonl"),
                                     ["timestamp", "input_length", "output_length", "hash_ids"])
    write_trace("mooncake", trace, {
        "num_input_tokens": [r["input_length"] for r in recs],
        "num_output_tokens": [r["output_length"] for r in recs],
        "arrival_s": [r["timestamp"] / 1000 for r in recs],  # raw: milliseconds
        "hashed_input": [r["hash_ids"] for r in recs],
    }, rows_read=read, dropped=dropped, description=DESCRIPTION[trace], known_issues=ISSUES[trace], tokens_per_hash_block=512)


if __name__ == "__main__":
    main(SOURCE, {t: parse for t in DESCRIPTION}, __doc__)
