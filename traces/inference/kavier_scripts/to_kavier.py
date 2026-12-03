#!/usr/bin/env python3
"""Convert traces from the unified format (parsed_data/) to the input format of `kavier inference` (kavier_data/).

    python3 to_kavier.py                                  # every trace
    python3 to_kavier.py mooncake qwen-bailian/to-c       # only some sources or traces

Output: kavier_data/<source>/<trace>.parquet, one row per request in arrival order, with only the columns Kavier reads:

  num_input_tokens, num_output_tokens   always; requests without these counts are left out
  session_id                            if the trace has conversations
  input_tokens, output_tokens           if the trace has block hashes: each hash ID is repeated once per token of its block,
                                        so requests with the same prefix have the same first tokens (no real token IDs)

input_tokens is left out if the hashes only cover part of the prompts (ServeGen conversations): Kavier would take the few known
tokens for the start of the prompt and count prefix-cache hits that the data does not support.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
IN_DIR = ROOT / "parsed_data"
OUT_DIR = ROOT / "kavier_data"
TOKENS = {  # Kavier column -> (hash column, token count column)
    "input_tokens": ("hashed_input", "num_input_tokens"),
    "output_tokens": ("hashed_output", "num_output_tokens"),
}
MIN_COVERAGE = 0.95  # share of the tokens that the hashes must cover
ROWS, ROWS_WITH_TOKENS = 500_000, 2_000  # per batch; the expanded token lists are large


def covered(lengths, counts, block):
    """Tokens covered by the hashes of each request; the last block may be partial."""
    return np.minimum(lengths * block, counts)


def coverage(file, hashes, count, block):
    """Share of all tokens in a trace that its hashes cover."""
    known = total = 0
    for batch in file.iter_batches(ROWS_WITH_TOKENS, columns=[hashes, count]):
        counts = batch[count].fill_null(0).to_numpy()
        lengths = pc.list_value_length(batch[hashes]).fill_null(0).to_numpy()
        known += covered(lengths, counts, block).sum()
        total += counts.sum()
    return known / total


def expand(hashes, counts, block):
    """Lists of block hashes -> lists of tokens: every hash repeated for each token that its block covers."""
    lengths = pc.list_value_length(hashes).fill_null(0).to_numpy()
    tokens = covered(lengths, counts, block)
    repeats = np.full(lengths.sum(), block)
    last = np.cumsum(lengths)[lengths > 0] - 1
    repeats[last] = (tokens - (lengths - 1) * block)[lengths > 0]
    if (repeats <= 0).any():
        raise ValueError("a request has more blocks than its token count allows")
    values = np.repeat(hashes.flatten().to_numpy(), repeats)
    offsets = np.concatenate([[0], np.cumsum(tokens)])
    return pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), pa.array(values).cast(pa.int32()))


def convert(trace):
    file = pq.ParquetFile(IN_DIR / trace["file"])
    block, fill = trace["tokens_per_hash_block"], trace["column_fill"]
    columns, notes = ["num_input_tokens", "num_output_tokens"], []
    if fill["session_id"] > 0:
        columns.append("session_id")
    expanded = []
    for name, (hashes, count) in TOKENS.items():
        if fill[hashes] > 0:
            share = coverage(file, hashes, count, block)
            if share >= MIN_COVERAGE:
                expanded.append(name)
            else:
                notes.append(f"no {name}: the hashes cover only {share:.1%} of the tokens")
    schema = pa.schema([pa.field(c, pa.int64()) for c in columns] + [pa.field(c, pa.list_(pa.int32())) for c in expanded])

    path = OUT_DIR / trace["file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp, rows = path.with_suffix(".tmp"), 0
    with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
        for batch in file.iter_batches(ROWS_WITH_TOKENS if expanded else ROWS, columns=columns + [TOKENS[c][0] for c in expanded]):
            batch = batch.filter(pc.and_(batch["num_input_tokens"].is_valid(), batch["num_output_tokens"].is_valid()))
            if not len(batch):
                continue
            arrays = [batch[c] for c in columns]
            arrays += [expand(batch[TOKENS[c][0]], batch[TOKENS[c][1]].to_numpy(), block) for c in expanded]
            writer.write_batch(pa.record_batch(arrays, schema=schema))
            rows += len(batch)
    tmp.replace(path)
    if rows < trace["row_count"]:
        notes.append(f"left out {trace['row_count'] - rows:,} requests without token counts")
    print(f"{trace['trace_id']}: {rows:,} requests, {path.stat().st_size / 1e6:,.1f} MB, columns: {', '.join(schema.names)}")
    for note in notes:
        print(f"  {note}")


def main():
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="source[/trace]", help="what to convert (default: every trace)")
    args = parser.parse_args()
    traces = [t for t in json.loads((IN_DIR / "metadata" / "traces.json").read_text()) if t["file"]]
    unknown = set(args.names) - {t["trace_id"] for t in traces} - {t["source_id"] for t in traces}
    if unknown:
        parser.error(f"unknown or empty: {', '.join(sorted(unknown))}; choose from {', '.join(t['trace_id'] for t in traces)}")
    missing = []
    for trace in traces:
        if args.names and not {trace["trace_id"], trace["source_id"]} & set(args.names):
            continue
        if (IN_DIR / trace["file"]).exists():
            convert(trace)
        else:
            missing.append(trace["trace_id"])  # ghcp-2026 and swissai are not in git
    if missing:
        sys.exit(f"not converted, no parquet file: {', '.join(missing)}. Run the download and parser scripts first.")


if __name__ == "__main__":
    main()
