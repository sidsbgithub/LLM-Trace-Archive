#!/usr/bin/env python3
"""Run every analysis script and write the overview analysis_results/README.md. Optional arguments: topics, e.g. `latency kv_cache`."""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from common import OUT_DIR, num, pct, seconds

TOPICS = {"token_share": "share of input and output tokens", "medians": "medians of every trace",
          "latency": "is a long latency due to the input or the output tokens", "kv_cache": "cache hits for different KV cache policies",
          "failures": "failed and cancelled requests"}


def read(topic, name, columns, rows=None):
    path = OUT_DIR / topic / f"{name}.csv"
    if not path.exists():  # no trace with this data is present
        return pd.DataFrame(columns=columns, dtype=float)
    df = pd.read_csv(path)
    return (df.query(rows) if rows else df).set_index("trace")[columns]


def overview():
    df = read("medians", "medians", ["requests", "num_input_tokens_median", "num_output_tokens_median", "latency_s_median"]).join([
        read("token_share", "token_share", ["input_share", "output_share"]), read("latency", "latency_causes", ["main_cause"]),
        read("kv_cache", "hits_by_cache_size", ["LRU", "optimal"], "limit == 1_000_000"), read("kv_cache", "hits_unlimited", ["token_hit_ratio"]),
        read("kv_cache", "hits_observed", ["token_hit_ratio"], "group == 'all requests'").rename(columns={"token_hit_ratio": "observed"}),
        read("failures", "failures", ["error_share"])])
    formats = {
        "requests": ("Requests", num), "input_share": ("Input tokens", pct), "output_share": ("Output tokens", pct),
        "num_input_tokens_median": ("Median input", num), "num_output_tokens_median": ("Median output", num),
        "latency_s_median": ("Median latency (s)", seconds), "main_cause": ("Long latency due to", lambda x: "-" if pd.isna(x) else x),
        "LRU": ("Cache hits, LRU 1M tokens", pct), "optimal": ("optimal 1M", pct), "token_hit_ratio": ("unlimited", pct),
        "observed": ("observed", pct), "error_share": ("Error rate", pct)}
    lines = ["# Analysis of the inference traces", "", "Written by `analysis_scripts/run_all.py`. `-`: the trace does not have the data.", "",
             "| Trace | " + " | ".join(h for h, _ in formats.values()) + " |", "|---" + "|---:" * len(formats) + "|"]
    lines += [f"| {trace} | " + " | ".join(f(row[c]) for c, (_, f) in formats.items()) + " |" for trace, row in df.iterrows()]
    lines += ["", *(f"- [{topic}]({topic}/report.md): {text}" for topic, text in TOPICS.items()), ""]
    (OUT_DIR / "README.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topics", nargs="*", metavar="topic", help=f"default: all ({', '.join(TOPICS)})")
    topics = parser.parse_args().topics or list(TOPICS)
    if unknown := set(topics) - set(TOPICS):
        parser.error(f"unknown topic {', '.join(sorted(unknown))}; choose from {', '.join(TOPICS)}")
    for topic in topics:
        subprocess.run([sys.executable, Path(__file__).with_name(f"{topic}.py")], check=True)
    if all((OUT_DIR / t / "report.md").exists() for t in TOPICS):
        overview()
        print(f"overview: {OUT_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
