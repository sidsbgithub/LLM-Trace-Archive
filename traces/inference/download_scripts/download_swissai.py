#!/usr/bin/env python3
"""Swiss AI / DataSys serving trace: all (trace.jsonl, 6.98 GB) and qwen3-32b-buckets-sample (1 MB).

The licence is unclear: do not redistribute the raw or the parsed files. Only the first 1 MB of qwen3-32b-buckets.jsonl
(4.62 GB) is fetched, cut after the last complete line.
"""
from common import File, main

BASE = "https://huggingface.co/datasets/eth-easl/swissai-serving-trace/resolve/main/"
FILES = [
    File("all", BASE + "trace.jsonl", "79c92fd40752e40a6cac1fc897491ea2f54f37939dc4dcc48c96ea06383c81b7"),
    File("qwen3-32b-buckets-sample", BASE + "qwen3-32b-buckets.jsonl",
         "577b9096a93f48573f2f56137f25b2efd91de26be5107d20f3bafc49ab1cb9d8",
         name="qwen3-32b-buckets.sample.jsonl", first_bytes=1_000_000),
]

if __name__ == "__main__":
    main("swissai", FILES, __doc__)
