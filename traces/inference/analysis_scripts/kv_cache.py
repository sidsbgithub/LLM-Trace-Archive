#!/usr/bin/env python3
"""Prefix cache hits for different KV cache policies -> analysis_results/kv_cache/

Simulation (traces with hashed prompts): requests arrive one after the other at one cache that starts empty. A prompt is a chain of
blocks; a block is only reusable if everything before it is the same, so its identity is (previous block, hash ID). The hit of a
request is the run of cached blocks at the start of its prompt. Afterwards all its blocks are in the cache, and the policy decides
which blocks have to leave:

  LRU      the block not used for the longest time (what vLLM and SGLang do)
  LFU      the block used the fewest times since it entered the cache, ties by LRU
  FIFO     the block that entered the cache first
  optimal  the block that is needed again the latest (Belady); needs to know the future: the upper bound for a cache size
  TTL      no size limit, a block leaves when it was not used for a given time
  unlimited: nothing ever leaves; the upper bound for a trace

Of blocks that are equally good to evict, the end of a prompt goes before its start, because the end is useless without the start.

Observed hits: traces with num_cached_tokens (GitHub Copilot) say what the cache of the provider really did.
"""
import heapq
import os
import tempfile
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import AQUA, BLUE, DATA_DIR, INK, INK2, ORANGE, Report, has, load, num, pct, tokens, traces

SIZES = [100_000, 300_000, 1_000_000, 3_000_000, 10_000_000, 30_000_000, 100_000_000]  # tokens
TTLS = [60, 300, 900, 1800, 3600]  # seconds
MIN_COVERAGE = 0.5  # share of the prompt tokens that the hashes must cover


def coverage(trace):
    hashes = pq.read_table(DATA_DIR / trace["file"], columns=["hashed_input", "num_input_tokens"])
    blocks = sum(len(c.flatten()) for c in hashes["hashed_input"].chunks)
    return blocks * trace["tokens_per_hash_block"] / sum(hashes["num_input_tokens"].drop_null().to_pylist())


def read_blocks(trace):
    """-> blocks of all prompts in one array, start of each prompt in it, prompt lengths, arrivals, sessions."""
    table = pq.read_table(DATA_DIR / trace["file"], columns=["hashed_input", "num_input_tokens", "arrival_s", "session_id"])
    table = table.filter(table["hashed_input"].is_valid()).sort_by("arrival_s").combine_chunks()
    hashes = table["hashed_input"].chunk(0)
    ids, starts = hashes.flatten().to_numpy(), np.concatenate([[0], np.cumsum(hashes.value_lengths().to_numpy())])
    base, known, blocks = int(ids.max()) + 2, {}, np.empty(len(ids), np.int32)
    for a, b in zip(starts[:-1].tolist(), starts[1:].tolist()):
        block, chain = -1, []
        for i in ids[a:b].tolist():
            block = known.setdefault((block + 1) * base + i, len(known))
            chain.append(block)
        blocks[a:b] = chain
    return (blocks, starts, table["num_input_tokens"].to_numpy(), table["arrival_s"].to_numpy(),
            pd.factorize(table["session_id"].to_pandas())[0])


def lru(prompts, capacity):
    cache = OrderedDict()
    for blocks in prompts:
        yield leading_run(blocks, cache)
        for b in reversed(blocks[:capacity]):  # the start of the prompt is used last, so it stays longest
            cache[b] = None
            cache.move_to_end(b)
        while len(cache) > capacity:
            cache.popitem(last=False)


def fifo(prompts, capacity):
    cache = OrderedDict()
    for blocks in prompts:
        yield leading_run(blocks, cache)
        for b in reversed(blocks[:capacity]):
            if b not in cache:
                cache[b] = None
        while len(cache) > capacity:
            cache.popitem(last=False)


def lfu(prompts, capacity):
    uses, by_uses = {}, defaultdict(OrderedDict)  # block -> uses, uses -> blocks with that many (least recently used first)
    for blocks in prompts:
        yield leading_run(blocks, uses)
        for b in reversed(blocks[:capacity]):
            n = uses.get(b, 0)
            if n:
                del by_uses[n][b]
            uses[b] = n + 1
            by_uses[n + 1][b] = None
        n = 1
        while len(uses) > capacity:
            while not by_uses[n]:
                n += 1
            del uses[by_uses[n].popitem(last=False)[0]]


def optimal(prompts, capacity):
    depth = max(map(len, prompts)) + 1
    upcoming, following = {}, [None] * len(prompts)  # for each prompt and block: the next prompt with the same block
    for t in range(len(prompts) - 1, -1, -1):
        following[t] = [upcoming.get(b) for b in prompts[t]]
        upcoming.update(dict.fromkeys(prompts[t], t))
    cache, heap = set(), []  # the heap has the block needed last on top; its key names it: prompt * depth + position in the prompt
    for t, blocks in enumerate(prompts):
        yield leading_run(blocks, cache)
        for position, (b, following_t) in enumerate(zip(blocks, following[t])):
            if following_t is None:
                cache.discard(b)
            else:
                cache.add(b)
                heapq.heappush(heap, -(following_t * depth + position))
        while len(cache) > capacity:
            later, position = divmod(-heapq.heappop(heap), depth)
            cache.discard(prompts[later][position])


POLICIES = {"LRU": lru, "LFU": lfu, "FIFO": fifo, "optimal": optimal}


def leading_run(blocks, cache):
    run = 0
    for b in blocks:
        if b not in cache:
            break
        run += 1
    return run


def simulate(path, policy, capacity):
    """Run in its own process -> number of cached blocks at the start of each prompt."""
    data = np.load(path)
    blocks, starts = data["blocks"], data["starts"].tolist()
    prompts = [blocks[a:b].tolist() for a, b in zip(starts[:-1], starts[1:])]
    return np.fromiter(POLICIES[policy](prompts, capacity), np.int64, len(prompts))


def runs_within(blocks, starts, arrival, ttl=np.inf, session=None):
    """Cached blocks at the start of each prompt, without a size limit: those used in the last `ttl` seconds (by the same session)."""
    prompt = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    key = blocks.astype(np.int64) if session is None else blocks.astype(np.int64) * (session.max() + 2) + session[prompt]
    order = np.argsort(key, kind="stable")
    again = key[order][1:] == key[order][:-1]
    hit = np.zeros(len(blocks), bool)
    hit[order[1:]] = again & (arrival[prompt[order[1:]]] - arrival[prompt[order[:-1]]] <= ttl)
    return np.bincount(prompt[hit], minlength=len(starts) - 1)  # a block was used at least as recently as those after it


def stats(trace, policy, limit, runs, inputs):
    hit = np.minimum(runs * trace["tokens_per_hash_block"], inputs)
    share = hit / np.maximum(inputs, 1)
    return {"trace": trace["trace_id"], "policy": policy, "limit": limit, "token_hit_ratio": hit.sum() / inputs.sum(),
            "requests_with_hit": (hit > 0).mean(), "request_hit_share_median": np.median(share)}


def panels(names, draw, xlabel, ticks, labels):
    columns = 4
    rows = -(-len(names) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(11.5, 2.6 * rows + 0.4), sharey=True, squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for i, (ax, name) in enumerate(zip(axes.flat, names)):
        draw(ax, name)
        ax.set(title=name, ylim=(0, 1), xscale="log", xlabel=xlabel if i + columns >= len(names) else "")
        ax.set_xticks(ticks, labels)
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("cached prompt tokens")
    return fig


def size_chart(df, best):
    def draw(ax, name):
        ax.axhline(best[name], color=INK2, linewidth=1.2, linestyle=(0, (4, 3)), label="unlimited cache")
        for policy, color in (("optimal", INK), ("LRU", BLUE), ("LFU", ORANGE), ("FIFO", AQUA)):
            d = df[(df["trace"] == name) & (df["policy"] == policy)]
            ax.plot(d["limit"], d["token_hit_ratio"], color=color, label=policy, marker="o", markersize=4.5, markeredgecolor="white",
                    markeredgewidth=0.6)
    fig = panels(list(best), draw, "cache size (tokens)", SIZES[::2], [tokens(s) for s in SIZES[::2]])
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=5)
    return fig


def ttl_chart(df, best):
    def draw(ax, name):
        d = df[df["trace"] == name]
        ax.axhline(best[name], color=INK2, linewidth=1.2, linestyle=(0, (4, 3)), label="never expires")
        ax.plot(d["limit"], d["token_hit_ratio"], color=BLUE, marker="o", markersize=5, markeredgecolor="white", label="expires after")
    fig = panels(list(best), draw, "time without use (min)", TTLS, [f"{t / 60:g}" for t in TTLS])
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2)
    return fig


def simulated(report, found):
    by_size, by_ttl, bounds = [], [], []
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1)) as pool:
        jobs = []
        for i, trace in enumerate(found):
            blocks, starts, inputs, arrival, session = read_blocks(trace)
            path, size = Path(tmp) / f"{i}.npz", trace["tokens_per_hash_block"]
            np.savez(path, blocks=blocks, starts=starts)
            unique = int(blocks.max()) + 1
            unlimited = stats(trace, "unlimited", np.inf, runs_within(blocks, starts, arrival), inputs)
            own = runs_within(blocks, starts, arrival, session=session) if has(trace, "session_id") else None
            bounds.append({**unlimited, "requests": len(inputs), "distinct_prompt_tokens": round(inputs.sum() * (1 - unlimited["token_hit_ratio"])),
                           "duration_s": arrival[-1] - arrival[0],
                           "same_session_token_hit_ratio": np.nan if own is None else stats(trace, "", 0, own, inputs)["token_hit_ratio"]})
            by_ttl += [stats(trace, "TTL", ttl, runs_within(blocks, starts, arrival, ttl), inputs) for ttl in TTLS]
            for limit in SIZES:
                for policy in POLICIES:
                    if limit // size >= unique:  # everything fits
                        by_size.append({**unlimited, "policy": policy, "limit": limit})
                    else:
                        jobs.append((trace, policy, limit, inputs, pool.submit(simulate, path, policy, limit // size)))
        for trace, policy, limit, inputs, job in jobs:
            by_size.append(stats(trace, policy, limit, job.result(), inputs))
    rank = {t["trace_id"]: i for i, t in enumerate(found)}
    by_size = pd.DataFrame(by_size).sort_values(["trace", "policy", "limit"], key=lambda c: c.map(rank) if c.name == "trace" else c)
    by_ttl, bounds = pd.DataFrame(by_ttl), pd.DataFrame(bounds)
    best = dict(zip(bounds["trace"], bounds["token_hit_ratio"]))

    report.chart(size_chart(by_size, best), "hits_by_cache_size", "Share of the prompt tokens found in the cache, by size and policy. "
                 "The lines lie on top of each other where a trace fits into the cache")
    wide = by_size.pivot(index=["trace", "limit"], columns="policy", values="token_hit_ratio").reset_index()
    wide = wide.sort_values(["trace", "limit"], key=lambda c: c.map(rank) if c.name == "trace" else c)
    report.table(wide[["trace", "limit", *POLICIES]], "hits_by_cache_size", "Cached prompt tokens by cache size and policy", {
        "trace": ("Trace", None), "limit": ("Cache size (tokens)", tokens), **{p: (p, pct) for p in POLICIES}})
    by_size.rename(columns={"limit": "cache_size_tokens"}).to_csv(report.dir / "hits_by_cache_size_all.csv", index=False,
                                                                  float_format="%.6g")
    report.text("With the share of requests that have a hit and the hit share of the median request: "
                "[hits_by_cache_size_all.csv](hits_by_cache_size_all.csv)")

    report.chart(ttl_chart(by_ttl, best), "hits_by_ttl", "Share of the prompt tokens found in a cache without size limit, by time to live")
    wide = by_ttl.pivot(index="trace", columns="limit", values="token_hit_ratio").loc[list(best)]
    wide.columns = [f"ttl_{int(t)}s" for t in wide.columns]
    report.table(wide.assign(unlimited=best).reset_index(), "hits_by_ttl", "Cached prompt tokens by time to live", {
        "trace": ("Trace", None), **{f"ttl_{t}s": (f"{t // 60} min", pct) for t in TTLS}, "unlimited": ("Never expires", pct)})

    report.table(bounds.drop(columns=["policy", "limit"]), "hits_unlimited", "Unlimited cache: the most that can be reused", {
        "trace": ("Trace", None), "requests": ("Requests", num), "duration_s": ("Length of the trace (min)", lambda x: num(x / 60)),
        "distinct_prompt_tokens": ("Distinct prompt tokens", num), "token_hit_ratio": ("Cached prompt tokens", pct),
        "same_session_token_hit_ratio": ("if only the own session is reused", pct), "requests_with_hit": ("Requests with a hit", pct),
        "request_hit_share_median": ("Cached share, median request", pct)})


def observed(report, found):
    rows = []
    for trace in found:
        df = load(trace, ["num_input_tokens", "num_cached_tokens", "session_id", "initiator", "arrival_s"])
        df = df.sort_values("arrival_s", kind="stable")
        first = ~df["session_id"].duplicated() & df["session_id"].notna()
        groups = {"all requests": df["num_input_tokens"].notna(), "first call of a session": first,
                  "later calls of a session": ~first & df["session_id"].notna(),
                  **{f"initiator: {i}": df["initiator"] == i for i in df["initiator"].dropna().unique()}}
        valid = df["num_cached_tokens"].notna() & (df["num_input_tokens"] > 0)
        for name, mask in groups.items():
            d = df[mask & valid]
            share = d["num_cached_tokens"] / d["num_input_tokens"]
            rows.append({"trace": trace["trace_id"], "group": name, "requests": len(d),
                         "token_hit_ratio": d["num_cached_tokens"].sum() / d["num_input_tokens"].sum(),
                         "requests_with_hit": (share > 0).mean(), "request_hit_share_median": share.median(),
                         "cached_tokens_median": d["num_cached_tokens"].median()})
    report.table(pd.DataFrame(rows), "hits_observed", "Observed in production", {
        "trace": ("Trace", None), "group": ("Requests of", None), "requests": ("Requests", num),
        "token_hit_ratio": ("Cached prompt tokens", pct), "requests_with_hit": ("Requests with a hit", pct),
        "request_hit_share_median": ("Cached share, median request", pct), "cached_tokens_median": ("Cached tokens, median", num)})


def main():
    hashed, logged, skipped = [], [], []
    for trace in traces():
        if has(trace, "num_cached_tokens"):
            logged.append(trace)
        if not (has(trace, "hashed_input") and trace["tokens_per_hash_block"]):
            continue
        share = coverage(trace)
        if share >= MIN_COVERAGE:
            hashed.append(trace)
        else:
            skipped.append(f"{trace['trace_id']} (the hashes cover only {share:.1%} of the prompt tokens)")
    report = Report("kv_cache", "KV cache hits", """
Simulated prefix cache for the traces with hashed prompts. The requests go one after the other to one cache that starts empty.

- **LRU**: evicts the block not used for the longest time (what vLLM and SGLang do). **LFU**: the block used the fewest times.
  **FIFO**: the block that entered first. **optimal**: the block needed again the latest; it knows the future, so no policy can do better.
- **Time to live**: no size limit, but a block leaves when it was not used for that time.
- **Cached prompt tokens**: tokens found in the cache / all prompt tokens.
- **Cache size** is in tokens, because the bytes depend on the model. Llama 3 70B in 16 bit needs 320 KiB per token, so 1M tokens
  are about 330 GB.

Only prompts enter the cache: answers are not hashed in the traces, they count from the next prompt that contains them. A real
server reaches a bit less, because requests overlap in time and the load is spread over several machines.
""")
    if hashed:
        simulated(report, hashed)
    if skipped:
        report.text(f"Not simulated: {', '.join(skipped)}.")
    if logged:
        observed(report, logged)
    report.write()


if __name__ == "__main__":
    main()
